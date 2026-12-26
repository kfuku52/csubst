import errno
import hashlib
import json
import os
import socket
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from csubst import model_resources
from csubst import main_download
from csubst import resource_cache
from csubst import structure_resources


def test_resolve_cache_dir_prefers_explicit_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_CACHE_DIR", str(tmp_path / "env-cache"))
    assert resource_cache.resolve_cache_dir(tmp_path / "explicit") == str(tmp_path / "explicit")


def test_path_lock_prevents_concurrent_writes_through_directory_alias(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(real, target_is_directory=True)
    lock = resource_cache.resolve_path_lock_path(real / 'cache.tsv')
    alias_lock = resource_cache.resolve_path_lock_path(alias / 'cache.tsv')
    with resource_cache.acquire_exclusive_lock(lock):
        with pytest.raises(TimeoutError):
            with resource_cache.acquire_exclusive_lock(alias_lock, poll_seconds=.01, timeout_seconds=.05):
                pytest.fail('An alias acquired a second lock on the same cache.')


def test_acquire_exclusive_lock_rejects_symlink(tmp_path):
    lock_path = tmp_path / "resource.lock"
    os.symlink(tmp_path / "missing-target", lock_path)
    with pytest.raises(IsADirectoryError, match="lock path"):
        with resource_cache.acquire_exclusive_lock(
            lock_path,
            heartbeat_seconds=0.05,
            stale_seconds=0.2,
            poll_seconds=0.01,
            timeout_seconds=0.1,
        ):
            pass


@pytest.fixture
def tracked_lock(tmp_path, monkeypatch):
    lock_path = tmp_path / "resource.lock"
    descriptors = []
    real_open = os.open

    def track_open(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if path == str(lock_path):
            descriptors.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track_open)
    return lock_path, descriptors


def _assert_descriptor_closed(descriptors):
    (fd,) = descriptors
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize(
    "target, name, error",
    [
        (os, "fstat", KeyboardInterrupt),
        (resource_cache, "_build_lock_metadata", RuntimeError),
        (os, "fdopen", OSError),
        (os, "fsync", OSError),
        (os, "fsync", KeyboardInterrupt),
        (resource_cache, "_start_heartbeat", RuntimeError),
        (resource_cache, "_start_heartbeat", KeyboardInterrupt),
    ],
    ids=["fstat-interrupt", "metadata", "fdopen", "fsync", "fsync-interrupt", "heartbeat", "heartbeat-interrupt"],
)
def test_lock_setup_failure_closes_descriptor_and_allows_retry(tracked_lock, monkeypatch, target, name, error):
    lock_path, descriptors = tracked_lock
    original = getattr(target, name)
    failure = error("setup failed")

    def fail_once(*args, **kwargs):
        patch.setattr(target, name, original)
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(target, name, fail_once)
        with pytest.raises(error) as exc:
            with resource_cache.acquire_exclusive_lock(lock_path):
                pytest.fail("Entered a lock after setup failed")
    assert exc.value is failure
    _assert_descriptor_closed(descriptors)
    assert not lock_path.exists()
    with resource_cache.acquire_exclusive_lock(lock_path, timeout_seconds=0.1):
        assert json.loads(lock_path.read_text())["format"] == resource_cache.LOCK_FORMAT
    assert not lock_path.exists()


def test_interrupt_after_heartbeat_starts_stops_worker(tracked_lock, monkeypatch):
    lock_path, descriptors = tracked_lock
    started = []
    start = threading.Thread.start

    def interrupt(thread):
        start(thread)
        started.append(thread)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", interrupt)
    with pytest.raises(KeyboardInterrupt):
        with resource_cache.acquire_exclusive_lock(lock_path):
            pytest.fail("Entered a lock after interrupted heartbeat startup")
    (thread,) = started
    assert not thread.is_alive()
    _assert_descriptor_closed(descriptors)
    assert not lock_path.exists()


@pytest.mark.parametrize("successor", [None, b'{"', b'{"owner_token": "successor'])
def test_failed_lock_write_removes_only_own_partial_data(tracked_lock, monkeypatch, successor):
    lock_path, descriptors = tracked_lock
    failure = OSError("lock setup failed")
    fdopen = os.fdopen

    def faulty_open(fd, **kwargs):
        if successor is not None:
            lock_path.write_bytes(successor)
            raise failure

        def short_write(payload):
            os.write(fd, payload[:2].encode())
            raise failure

        handle = fdopen(fd, **kwargs)
        handle.write = short_write
        return handle

    monkeypatch.setattr(os, "fdopen", faulty_open)
    with pytest.raises(OSError) as exc:
        with resource_cache.acquire_exclusive_lock(lock_path):
            pytest.fail("Entered with an incomplete lock")
    assert exc.value is failure
    _assert_descriptor_closed(descriptors)
    if successor is None:
        assert not lock_path.exists()
    else:
        assert lock_path.read_bytes() == successor


@pytest.mark.parametrize("stage", ["fsync", "heartbeat"])
@pytest.mark.parametrize("replacement", ["rename", "rewrite", "copy"])
@pytest.mark.parametrize("error", [None, OSError, KeyboardInterrupt])
def test_lock_setup_preserves_successor_without_entering(tracked_lock, monkeypatch, stage, replacement, error):
    lock_path, descriptors = tracked_lock
    payload = json.dumps(resource_cache._build_lock_metadata("successor")) + "\n"
    failure = error("setup failed") if error else None
    started = []
    start = resource_cache._start_heartbeat

    def replace_lock(*args, **kwargs):
        nonlocal payload
        original = lock_path.stat()
        if replacement == "rewrite":
            lock_path.write_text(payload)
        else:
            if replacement == "copy":
                payload = lock_path.read_text()
            successor = lock_path.with_name("successor")
            successor.write_text(payload)
            successor.replace(lock_path)
        assert os.path.samestat(original, lock_path.stat()) == (replacement == "rewrite")
        if failure:
            raise failure

    def start_heartbeat(*args, **kwargs):
        if stage == "heartbeat":
            replace_lock()
        heartbeat = start(*args, **kwargs)
        started.append(heartbeat)
        return heartbeat

    if stage == "fsync":
        monkeypatch.setattr(os, "fsync", replace_lock)
    monkeypatch.setattr(resource_cache, "_start_heartbeat", start_heartbeat)
    with pytest.raises(error or OSError) as exc:
        with resource_cache.acquire_exclusive_lock(lock_path, timeout_seconds=0.1):
            pytest.fail("Entered a successor's lock")
    if failure:
        assert exc.value is failure
    else:
        assert "ownership lost" in str(exc.value)
    _assert_descriptor_closed(descriptors)
    assert lock_path.read_text() == payload
    if stage == "fsync" or failure:
        assert not started
    else:
        ((stop, thread),) = started
        assert stop.is_set()
        assert not thread.is_alive()


@pytest.mark.parametrize("successor", [False, True])
def test_interrupt_while_previous_owner_releases_lock(tracked_lock, monkeypatch, successor):
    lock_path, descriptors = tracked_lock
    payload = json.dumps(resource_cache._build_lock_metadata("successor")) + "\n"
    failure = KeyboardInterrupt()
    join = threading.Thread.join

    def interrupt_join(thread, timeout):
        join(thread, timeout)
        assert not thread.is_alive()
        if successor:
            lock_path.write_text(payload)
        raise failure

    with ExitStack() as previous, monkeypatch.context() as patch:
        previous.enter_context(resource_cache.acquire_exclusive_lock(lock_path))
        patch.setattr(threading.Thread, "join", interrupt_join)
        patch.setattr(time, "sleep", lambda _: previous.close())
        with pytest.raises(KeyboardInterrupt) as exc:
            with resource_cache.acquire_exclusive_lock(lock_path, timeout_seconds=0.1):
                pytest.fail("Entered while the previous owner was releasing the lock")
    assert exc.value is failure
    _assert_descriptor_closed(descriptors)
    if successor:
        assert lock_path.read_text() == payload
    else:
        assert not lock_path.exists()
        with resource_cache.acquire_exclusive_lock(lock_path, timeout_seconds=0.1):
            assert lock_path.exists()
        assert not lock_path.exists()


def test_acquire_exclusive_lock_reclaims_dead_same_host_owner(tmp_path, monkeypatch):
    lock_path = tmp_path / "resource.lock"
    lock_path.write_text(
        json.dumps(
            {
                "format": resource_cache.LOCK_FORMAT,
                "owner_token": "dead-owner",
                "hostname": socket.gethostname(),
                "boot_id": "boot-test",
                "pid": 999999,
                "created_at": time.time(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(resource_cache, "_resolve_local_boot_id", lambda: "boot-test")
    monkeypatch.setattr(resource_cache, "_is_process_alive", lambda pid: False)
    with resource_cache.acquire_exclusive_lock(
        lock_path,
        heartbeat_seconds=0.05,
        stale_seconds=0.2,
        poll_seconds=0.01,
        timeout_seconds=1,
    ):
        metadata = json.loads(lock_path.read_text(encoding="utf-8"))
        assert metadata["pid"] == os.getpid()
        assert metadata["owner_token"] != "dead-owner"
    assert not lock_path.exists()


def test_validate_required_files_rejects_symlinked_resource_root(tmp_path):
    real_root = tmp_path / "real"
    real_root.mkdir()
    (real_root / "payload.txt").write_text("payload\n", encoding="utf-8")
    linked_root = tmp_path / "linked"
    os.symlink(real_root, linked_root)
    with pytest.raises(FileNotFoundError, match="symbolic link"):
        resource_cache.validate_required_files(
            root_dir=linked_root,
            required_files=["payload.txt"],
        )


def test_acquire_exclusive_lock_heartbeat_keeps_lock_fresh(tmp_path):
    lock_path = tmp_path / "resource.lock"
    with resource_cache.acquire_exclusive_lock(
        lock_path,
        heartbeat_seconds=0.02,
        stale_seconds=0.2,
        poll_seconds=0.01,
        timeout_seconds=1,
    ):
        before = lock_path.stat().st_mtime_ns
        time.sleep(0.08)
        after = lock_path.stat().st_mtime_ns
        assert after > before


def test_acquire_exclusive_lock_does_not_remove_successor_lock(tmp_path):
    lock_path = tmp_path / "resource.lock"
    successor = {
        "format": resource_cache.LOCK_FORMAT,
        "owner_token": "successor-owner",
        "hostname": "remote-node",
        "boot_id": "remote-boot",
        "pid": 123,
        "created_at": time.time(),
    }
    with resource_cache.acquire_exclusive_lock(
        lock_path,
        heartbeat_seconds=0.05,
        stale_seconds=0.2,
        poll_seconds=0.01,
        timeout_seconds=1,
    ):
        lock_path.unlink()
        lock_path.write_text(json.dumps(successor) + "\n", encoding="utf-8")
    assert json.loads(lock_path.read_text(encoding="utf-8"))["owner_token"] == "successor-owner"


def test_acquire_exclusive_lock_times_out_for_live_same_host_owner(tmp_path, monkeypatch):
    lock_path = tmp_path / "resource.lock"
    lock_path.write_text(
        json.dumps(
            {
                "format": resource_cache.LOCK_FORMAT,
                "owner_token": "live-owner",
                "hostname": socket.gethostname(),
                "boot_id": "boot-test",
                "pid": 12345,
                "created_at": time.time(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(resource_cache, "_resolve_local_boot_id", lambda: "boot-test")
    monkeypatch.setattr(resource_cache, "_is_process_alive", lambda pid: True)
    with pytest.raises(TimeoutError, match="live-owner|Timed out"):
        with resource_cache.acquire_exclusive_lock(
            lock_path,
            heartbeat_seconds=0.02,
            stale_seconds=0.1,
            poll_seconds=0.01,
            timeout_seconds=0.05,
        ):
            pass
    assert lock_path.exists()


def test_directory_resource_is_atomically_published_with_manifest(tmp_path):
    cache_dir = tmp_path / "cache"
    resource_dir = cache_dir / "models" / "demo" / "v1"
    calls = []

    def populate(stage_dir):
        calls.append(stage_dir)
        with open(os.path.join(stage_dir, "payload.txt"), mode="w", encoding="utf-8") as handle:
            handle.write("payload")

    out = resource_cache.ensure_directory_resource(
        resource_id="demo-v1",
        resource_dir=resource_dir,
        populate=populate,
        required_files=["payload.txt"],
        cache_dir=cache_dir,
        poll_seconds=0.01,
        timeout_seconds=1,
    )
    assert out == str(resource_dir)
    assert len(calls) == 1
    assert resource_cache.is_directory_resource_ready(resource_dir, "demo-v1", verify_hashes=True)
    manifest = json.loads((resource_dir / resource_cache.RESOURCE_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["files"]["payload.txt"]["size"] == len("payload")

    resource_cache.ensure_directory_resource(
        resource_id="demo-v1",
        resource_dir=resource_dir,
        populate=lambda stage_dir: (_ for _ in ()).throw(AssertionError("should not repopulate")),
        required_files=["payload.txt"],
        cache_dir=cache_dir,
        poll_seconds=0.01,
        timeout_seconds=1,
    )
    assert len(calls) == 1


def test_failed_population_leaves_no_partial_resource_and_can_retry(tmp_path):
    cache_dir = tmp_path / "cache"
    resource_dir = cache_dir / "models" / "demo" / "v1"

    def fail_after_partial_write(stage_dir):
        with open(os.path.join(stage_dir, "payload.txt"), mode="w", encoding="utf-8") as handle:
            handle.write("partial")
        raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        resource_cache.ensure_directory_resource(
            resource_id="demo-v1",
            resource_dir=resource_dir,
            populate=fail_after_partial_write,
            required_files=["payload.txt"],
            cache_dir=cache_dir,
            poll_seconds=0.01,
            timeout_seconds=1,
        )
    assert not resource_dir.exists()

    def populate(stage_dir):
        with open(os.path.join(stage_dir, "payload.txt"), mode="w", encoding="utf-8") as handle:
            handle.write("complete")

    resource_cache.ensure_directory_resource(
        resource_id="demo-v1",
        resource_dir=resource_dir,
        populate=populate,
        required_files=["payload.txt"],
        cache_dir=cache_dir,
        poll_seconds=0.01,
        timeout_seconds=1,
    )
    assert (resource_dir / "payload.txt").read_text(encoding="utf-8") == "complete"


@pytest.fixture
def incomplete_resource(tmp_path):
    resource = tmp_path / "demo"
    resource.mkdir()
    (resource / "old.txt").write_text("keep")

    def populate(stage):
        (Path(stage) / "new.txt").write_text("ready")

    def refresh():
        return resource_cache.ensure_directory_resource(
            "demo", resource, populate, ["new.txt"], cache_dir=tmp_path, timeout_seconds=1,
        )

    return resource, refresh


@pytest.mark.parametrize("kind", ["symlink", "directory", "invalid-json", "invalid-utf8"])
def test_unusable_manifest_is_unavailable_offline_and_refreshed(incomplete_resource, tmp_path_factory, kind):
    resource, refresh = incomplete_resource
    refresh()
    manifest = resource / resource_cache.RESOURCE_MANIFEST_NAME
    outside = manifest.replace(tmp_path_factory.mktemp("outside") / "valid.json")
    original = outside.read_bytes()
    if kind == "symlink":
        manifest.symlink_to(outside)
    elif kind == "directory":
        manifest.mkdir()
    else:
        manifest.write_bytes(b"{" if kind == "invalid-json" else b"\xff")

    assert not resource_cache.is_directory_resource_ready(resource, "demo")
    with pytest.raises(FileNotFoundError, match="disabled"):
        resource_cache.ensure_directory_resource(
            "demo", resource, pytest.fail, ["new.txt"], cache_dir=resource.parent, no_download=True,
        )
    assert refresh() == str(resource)
    assert not manifest.is_symlink()
    assert outside.read_bytes() == original
    assert resource_cache.is_directory_resource_ready(resource, "demo", verify_hashes=True)


@pytest.mark.parametrize("kind", [
    "file", "symlink",
    pytest.param("fifo", marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFOs")),
])
def test_manifest_replaced_on_open_is_never_read(incomplete_resource, monkeypatch, kind):
    resource, refresh = incomplete_resource
    refresh()
    manifest = resource / resource_cache.RESOURCE_MANIFEST_NAME
    replacement = resource / "replacement"
    real_open = os.open
    descriptors = []
    if kind == "symlink":
        monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)

    def swap(path, flags, *args, **kwargs):
        if path != str(manifest):
            return real_open(path, flags, *args, **kwargs)
        if hasattr(os, "O_NOFOLLOW"):
            assert flags & os.O_NOFOLLOW
        manifest.replace(replacement)
        if kind == "fifo":
            # Create the pipe only once a nonblocking open is guaranteed.
            assert flags & os.O_NONBLOCK
            os.mkfifo(manifest)
        elif kind == "symlink":
            manifest.symlink_to(replacement)
        else:
            manifest.write_bytes(replacement.read_bytes())
        fd = real_open(path, flags, *args, **kwargs)
        if kind == "fifo":
            replacement.replace(manifest)  # Keep any later open safe, too.
        descriptors.append(fd)
        return fd

    monkeypatch.setattr(os, "open", swap)
    monkeypatch.setattr(json, "load", lambda _: pytest.fail("read a replacement manifest"))
    assert not resource_cache.is_directory_resource_ready(resource, "demo")
    _assert_descriptor_closed(descriptors)


@pytest.mark.parametrize("event", ["replace", "read-error"])
def test_manifest_failure_during_read_closes_descriptor(incomplete_resource, monkeypatch, event):
    resource, refresh = incomplete_resource
    refresh()
    manifest = resource / resource_cache.RESOURCE_MANIFEST_NAME
    real_load = json.load
    descriptors = []

    def load(handle):
        descriptors.append(handle.fileno())
        if event == "read-error":
            raise OSError("unreadable manifest")
        data = real_load(handle)
        replacement = resource / "replacement"
        replacement.write_bytes(manifest.read_bytes())
        replacement.replace(manifest)
        return data

    monkeypatch.setattr(json, "load", load)
    assert not resource_cache.is_directory_resource_ready(resource, "demo")
    _assert_descriptor_closed(descriptors)


@pytest.mark.parametrize("step, error", [
    ("publish", OSError), ("publish", KeyboardInterrupt), ("backup", KeyboardInterrupt),
])
def test_failed_refresh_restores_previous_tree_and_allows_retry(incomplete_resource, monkeypatch, step, error):
    resource, refresh = incomplete_resource
    original = resource.stat()
    staging = resource.parent / ".csubst-staging"
    replace = os.replace
    failure = error("refresh interrupted")

    def fail_once(src, dst):
        if Path(src if step == "backup" else dst) != resource:
            return replace(src, dst)
        monkeypatch.setattr(os, "replace", replace)
        if step == "backup":
            replace(src, dst)  # The rename took effect before the interrupt.
        else:
            assert resource_cache.is_directory_resource_ready(src, "demo", verify_hashes=True)
        raise failure

    monkeypatch.setattr(os, "replace", fail_once)
    with pytest.raises(error) as exc:
        refresh()
    assert exc.value is failure
    assert os.path.samestat(original, resource.stat())
    assert (resource / "old.txt").read_text() == "keep"
    assert not list(staging.iterdir())

    assert refresh() == str(resource)
    assert not (resource / "old.txt").exists()
    assert resource_cache.is_directory_resource_ready(resource, "demo", verify_hashes=True)
    assert not list(staging.iterdir())


@pytest.mark.parametrize("conflict", ["successor", "restore-error", "published"])
def test_blocked_refresh_rollback_keeps_backup_and_successors(incomplete_resource, monkeypatch, conflict):
    resource, refresh = incomplete_resource
    original = resource.stat()
    replace = os.replace
    failure = KeyboardInterrupt("publish interrupted")

    def interrupt(src, dst):
        if Path(dst) != resource:
            return replace(src, dst)
        if (Path(src) / "old.txt").exists():
            if conflict == "restore-error":
                raise OSError("restore failed")
            return replace(src, dst)
        if conflict == "successor":
            resource.mkdir()  # Even an empty successor must block rollback.
        elif conflict == "published":
            replace(src, dst)
            Path(src).mkdir()
            (Path(src) / "successor.txt").write_text("keep")
        raise failure

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt) as exc:
        refresh()
    assert exc.value is failure
    staging = resource.parent / ".csubst-staging"
    (saved,) = staging.rglob("old.txt")
    assert os.path.samestat(original, saved.parent.stat())
    assert saved.read_text() == "keep"
    assert not list(staging.rglob("new.txt"))
    if conflict == "successor":
        assert not list(resource.iterdir())
    elif conflict == "published":
        assert (resource / "new.txt").read_text() == "ready"
        (successor,) = staging.rglob("successor.txt")
        assert successor.read_text() == "keep"
    else:
        assert not resource.exists()


def test_replaced_stage_is_neither_modified_nor_removed(tmp_path):
    def populate(stage):
        stage = Path(stage)
        stage.rename(tmp_path / "moved")
        stage.mkdir()
        (stage / "payload.txt").write_text("other")
        (stage / resource_cache.RESOURCE_MANIFEST_NAME).write_text("keep")

    with pytest.raises(OSError, match="replaced"):
        resource_cache.ensure_directory_resource(
            "demo", tmp_path / "demo", populate, ["payload.txt"], cache_dir=tmp_path,
        )
    assert not (tmp_path / "demo").exists()
    (manifest,) = tmp_path.rglob(resource_cache.RESOURCE_MANIFEST_NAME)
    assert manifest.read_text() == "keep"


@pytest.mark.parametrize("redirect", ["before", "during"])
def test_refresh_rejects_redirected_staging_parent(tmp_path, redirect):
    resource = tmp_path / "cache" / "demo"
    resource.mkdir(parents=True)
    (resource / "old.txt").write_text("keep")
    staging = resource.parent / ".csubst-staging"
    outside = tmp_path / "outside"
    if redirect == "before":
        outside.mkdir()
        staging.symlink_to(outside, target_is_directory=True)

    def populate(stage):
        assert redirect == "during", "populate must not run outside the cache"
        (Path(stage) / "new.txt").write_text("ready")
        # The stage itself still has the same inode through the new link.
        staging.rename(outside)
        staging.symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError, match=r"\.csubst-staging"):
        resource_cache.ensure_directory_resource(
            "demo", resource, populate, ["new.txt"], cache_dir=resource.parent,
        )
    assert (resource / "old.txt").read_text() == "keep"
    assert staging.is_symlink()
    if redirect == "before":
        assert not list(outside.iterdir())
    else:
        (stage,) = outside.iterdir()
        assert list(stage.iterdir()) == [stage / "new.txt"]
        assert (stage / "new.txt").read_text() == "ready"


def test_refresh_accepts_symlinked_cache_root(tmp_path):
    cache = tmp_path / "cache"
    (tmp_path / "real").mkdir()
    cache.symlink_to(tmp_path / "real", target_is_directory=True)
    resource = cache / "demo"
    resource.mkdir()
    (resource / "old.txt").write_text("old")

    def populate(stage):
        (Path(stage) / "new.txt").write_text("ready")

    assert resource_cache.ensure_directory_resource(
        "demo", resource, populate, ["new.txt"], cache_dir=cache,
    ) == str(resource)
    assert resource_cache.is_directory_resource_ready(resource, "demo", verify_hashes=True)
    assert not (resource / "old.txt").exists()
    assert not list((cache / ".csubst-staging").iterdir())


def test_ensure_vesm35m_downloads_only_required_pinned_files(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(model_resources, "VESM_EXPECTED_FILES", {})

    def fake_download_file(repo_id, filename, revision, local_dir):
        calls.append((repo_id, filename, revision))
        os.makedirs(local_dir, exist_ok=True)
        path = os.path.join(local_dir, filename)
        with open(path, mode="wb") as handle:
            handle.write((repo_id + ":" + filename + ":" + revision).encode("utf-8"))
        return path

    paths = model_resources.ensure_vesm35m_resource(
        cache_dir=tmp_path / "cache",
        poll_seconds=0.01,
        timeout_seconds=1,
        download_file=fake_download_file,
    )
    assert os.path.isfile(paths["checkpoint_path"])
    assert os.path.isfile(os.path.join(paths["base_model_dir"], "model.safetensors"))
    assert len(calls) == 1 + len(model_resources.VESM_BASE_FILES)
    assert calls[0] == (
        model_resources.VESM_REPO_ID,
        model_resources.VESM_CHECKPOINT_FILENAME,
        model_resources.VESM_REVISION,
    )
    calls.clear()
    model_resources.ensure_vesm35m_resource(
        cache_dir=tmp_path / "cache",
        poll_seconds=0.01,
        timeout_seconds=1,
        download_file=fake_download_file,
    )
    assert calls == []


@pytest.mark.parametrize('legacy_verify', [None, False, True])
def test_download_rejects_same_size_corrupt_vesm_files_offline(tmp_path, monkeypatch, legacy_verify):
    payload = b'valid model data'
    expected = {
        filename: {'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
        for filename in model_resources.VESM_REQUIRED_FILES
    }
    monkeypatch.setattr(model_resources, 'VESM_EXPECTED_FILES', expected)

    def fake_download_file(repo_id, filename, revision, local_dir):
        os.makedirs(local_dir, exist_ok=True)
        with open(os.path.join(local_dir, filename), 'wb') as handle:
            handle.write(payload)

    monkeypatch.setattr(model_resources, '_import_hf_hub_download', lambda: fake_download_file)
    config = {'resource': 'vesm-35m', 'resource_cache_dir': str(tmp_path / 'cache')}
    main_download.main_download(config)
    resource_dir = model_resources.resolve_vesm35m_resource_dir(config['resource_cache_dir'])
    checkpoint_path = os.path.join(resource_dir, model_resources.VESM_CHECKPOINT_FILENAME)
    with open(checkpoint_path, 'wb') as handle:
        handle.write(b'x' * len(payload))

    def unexpected_download():
        pytest.fail('Offline validation must not download a replacement')

    monkeypatch.setattr(model_resources, '_import_hf_hub_download', unexpected_download)
    with pytest.raises(ValueError, match='not available locally'):
        main_download.main_download({**config, 'verify': legacy_verify, 'no_download': True})


def test_resource_lock_rejects_non_finite_timing_values(tmp_path):
    lock_path = tmp_path / "resource.lock"
    with pytest.raises(ValueError, match="poll_seconds"):
        with resource_cache.acquire_exclusive_lock(
            lock_path,
            poll_seconds=float("nan"),
        ):
            pass
    with pytest.raises(ValueError, match="timeout_seconds"):
        with resource_cache.acquire_exclusive_lock(
            lock_path,
            timeout_seconds=float("inf"),
        ):
            pass


@pytest.mark.parametrize("use_symlink", [False, True])
def test_directory_resource_rejects_cache_root_without_removing_other_resources(tmp_path, use_symlink):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    sentinel = cache_dir / "other-resource.txt"
    sentinel.write_text("keep")
    resource_dir = cache_dir
    if use_symlink:
        resource_dir = tmp_path / "cache-alias"
        resource_dir.symlink_to(cache_dir, target_is_directory=True)

    def populate(stage_dir):
        with open(os.path.join(stage_dir, "payload.txt"), "w") as handle:
            handle.write("payload")

    with pytest.raises(ValueError, match="inside"):
        resource_cache.ensure_directory_resource(
            "demo", resource_dir, populate, ["payload.txt"], cache_dir=cache_dir,
        )
    assert sentinel.read_text() == "keep"


def test_structure_cache_repopulates_when_requested_filename_changes(tmp_path):
    options = dict(
        source="demo", structure_id="demo", url="https://example.org/demo.pdb",
        cache_dir=tmp_path / "cache", download_bytes=lambda *_: b"structure",
    )
    structure_resources.ensure_remote_structure(filename="old.pdb", **options)
    result = structure_resources.ensure_remote_structure(filename="new.pdb", **options)
    with open(result, "rb") as handle:
        assert handle.read() == b"structure"


@pytest.mark.parametrize("verify_existing", [False, True])
def test_directory_resource_revalidates_expected_files(tmp_path, verify_existing):
    cache_dir = tmp_path / "cache"
    resource_dir = cache_dir / "demo"
    payload = b"old"

    def populate(stage_dir):
        with open(os.path.join(stage_dir, "payload.txt"), "wb") as handle:
            handle.write(payload)

    options = dict(
        resource_id="demo", resource_dir=resource_dir, populate=populate,
        required_files=["payload.txt"], cache_dir=cache_dir, verify_existing=verify_existing,
    )
    resource_cache.ensure_directory_resource(**options)
    payload = b"new" if verify_existing else b"new-size"
    options["expected_files"] = {
        "payload.txt": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
    }
    with pytest.raises(FileNotFoundError, match="disabled"):
        resource_cache.ensure_directory_resource(**options, no_download=True)
    resource_cache.ensure_directory_resource(**options)
    assert (resource_dir / "payload.txt").read_bytes() == payload
