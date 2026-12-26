import errno
import gc
import io
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pytest

from csubst import output_manifest, resource_cache, runtime


def test_run_tempdir_cleanup_uses_original_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    borrowed = tmp_path / "caller"
    borrowed.mkdir()
    with runtime.run_tempdir_context(base_dir=tmp_path) as owned:
        os.environ["CSUBST_RUN_TMPDIR"] = str(borrowed)
    assert not os.path.exists(owned)
    assert borrowed.is_dir()
    runtime.cleanup_run_tempdir()
    assert borrowed.is_dir()


@pytest.mark.parametrize("replacement", ["directory", "file", "symlink"])
def test_run_tempdir_cleanup_preserves_renamed_directory_and_replacement(tmp_path, monkeypatch, replacement):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    with runtime.run_tempdir_context(base_dir=tmp_path) as owned:
        path = Path(owned)
        (path / "original").write_bytes(b"run data")
        moved = path.rename(tmp_path / "moved")
        if replacement == "directory":
            path.mkdir()
            (path / "sentinel").write_bytes(b"keep")
        elif replacement == "file":
            path.write_bytes(b"keep")
        else:
            path.symlink_to(moved, target_is_directory=True)

    assert "CSUBST_RUN_TMPDIR" not in os.environ
    assert (moved / "original").read_bytes() == b"run data"
    if replacement == "directory":
        assert (path / "sentinel").read_bytes() == b"keep"
    elif replacement == "file":
        assert path.read_bytes() == b"keep"
    else:
        assert path.is_symlink() and path.samefile(moved)


@pytest.mark.parametrize("recreate", [False, True], ids=["original", "recreated"])
def test_cleanup_run_tempdir_removes_only_the_original_directory(tmp_path, monkeypatch, recreate):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    path = Path(runtime.get_run_tempdir(create=True, base_dir=tmp_path))
    if recreate:
        path.rmdir()
        path.mkdir()
    sentinel = path / "sentinel"
    sentinel.write_bytes(b"keep")
    runtime.cleanup_run_tempdir()
    assert "CSUBST_RUN_TMPDIR" not in os.environ
    if recreate:
        assert sentinel.read_bytes() == b"keep"
    else:
        assert not path.exists()


def test_run_tempdir_interrupted_after_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        with runtime.run_tempdir_context(base_dir=tmp_path) as owned:
            path = Path(owned)
            moved = path.rename(tmp_path / "moved")
            path.mkdir()
            (path / "sentinel").write_bytes(b"keep")
            raise KeyboardInterrupt("interrupted")
    assert "CSUBST_RUN_TMPDIR" not in os.environ
    assert moved.is_dir()
    assert (path / "sentinel").read_bytes() == b"keep"


def test_run_tempdir_relative_base_survives_chdir_and_nested_context(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", "")
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    with runtime.run_tempdir_context(base_dir="scratch") as owned:
        path = Path(owned)
        assert path.parent == tmp_path / "scratch"
        (path / "nested").mkdir()
        (path / "nested" / "data").write_bytes(b"run data")
        decoy = other / "scratch" / path.name
        decoy.mkdir(parents=True)
        (decoy / "sentinel").write_bytes(b"keep")
        monkeypatch.chdir(other)
        with runtime.run_tempdir_context() as nested:
            assert nested == owned
        assert runtime.get_run_tempdir() == owned
        assert path.is_dir()
    assert "CSUBST_RUN_TMPDIR" not in os.environ
    assert not path.exists()
    assert (decoy / "sentinel").read_bytes() == b"keep"


def test_allocation_tempdir_preserves_run_lookup_and_ownership(tmp_path, monkeypatch):
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    monkeypatch.setenv("CSUBST_TMPDIR", "  ")
    assert runtime.allocation_tempdir() is None

    base = tmp_path / "base"
    monkeypatch.setenv("CSUBST_TMPDIR", str(base))
    assert runtime.get_run_tempdir(create=False) is None
    assert not base.exists()
    with runtime.run_tempdir_context() as owned:
        assert Path(owned).parent == base
        assert runtime.allocation_tempdir() == owned
    assert not list(base.iterdir())
    assert "CSUBST_RUN_TMPDIR" not in os.environ

    borrowed = tmp_path / "caller"
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(borrowed))
    assert runtime.get_run_tempdir(create=False) == str(borrowed)
    assert not borrowed.exists()
    with runtime.run_tempdir_context():
        assert runtime.allocation_tempdir() == str(borrowed)
        (borrowed / "keep").write_bytes(b"caller data")
    assert os.environ["CSUBST_RUN_TMPDIR"] == str(borrowed)
    runtime.cleanup_run_tempdir()
    assert (borrowed / "keep").read_bytes() == b"caller data"


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_state_memmap_cleans_up_failed_allocation(tmp_path, monkeypatch, error):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("CSUBST_TMPDIR", str(scratch))
    handles = []

    def fail(handle, **kwargs):
        handles.append(handle)
        assert Path(handle.name).parent == scratch
        raise error("mapping failed")

    monkeypatch.setattr(np, "memmap", fail)
    with pytest.raises(error, match="mapping failed"):
        runtime.create_state_memmap((2, 3), float, "tmp.csubst.state_tensor.mmap")
    assert handles[0].closed
    assert not list(scratch.iterdir())
    assert "CSUBST_RUN_TMPDIR" not in os.environ


def test_state_memmap_rejects_replacement_before_worker_handoff(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    target = tmp_path / "foreign"
    target.write_bytes(b"keep")
    memmap = np.memmap

    def replace_path(handle, **kwargs):
        path = Path(handle.name)
        path.unlink()
        path.symlink_to(target)
        return memmap(handle, **kwargs)

    monkeypatch.setattr(np, "memmap", replace_path)
    with pytest.raises(OSError, match="replaced during allocation"):
        runtime.create_state_memmap((2, 3), float, "tmp.csubst.state_tensor.mmap")
    assert target.read_bytes() == b"keep"
    link, = tmp_path.glob("*.mmap")
    assert link.is_symlink()


@pytest.mark.parametrize("replacement", ["file", "symlink"])
def test_state_memmap_cleanup_preserves_replacement(tmp_path, monkeypatch, replacement):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    state = runtime.create_state_memmap((2, 3), float, "tmp.csubst.state_tensor.mmap")
    path = Path(state.filename)
    moved = path.rename(tmp_path / "moved")
    if replacement == "symlink":
        path.symlink_to(moved)
    else:
        path.write_bytes(b"keep")
    del state
    gc.collect()
    assert moved.is_file()
    if replacement == "symlink":
        assert path.is_symlink()
    else:
        assert path.read_bytes() == b"keep"


def test_state_memmap_inherited_cleanup_leaves_parent_file(tmp_path, monkeypatch):
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    with runtime.run_tempdir_context(base_dir=tmp_path) as directory:
        state = runtime.create_state_memmap((2, 3), float, "tmp.csubst.state_tensor.mmap")
        path = Path(state.filename)
        assert path.parent == Path(directory)
        child_pid = os.getpid() + 1
        with monkeypatch.context() as child:
            child.setattr(os, "getpid", lambda: child_pid)
            del state
            gc.collect()
        assert path.is_file()
    assert not path.exists()


@pytest.mark.parametrize("alias_kind", ["directory_symlink", "file_symlink", "hardlink"])
def test_replace_file_preserves_same_file_aliases(tmp_path, alias_kind):
    source = tmp_path / "source.txt"
    source.write_text("simulation output")
    destination = tmp_path / "alias.txt"
    if alias_kind == "directory_symlink":
        alias_dir = tmp_path / "alias"
        alias_dir.symlink_to(tmp_path, target_is_directory=True)
        destination = alias_dir / source.name
    elif alias_kind == "file_symlink":
        destination.symlink_to(source)
    else:
        os.link(source, destination)
    assert runtime.replace_file_cross_device(source, destination) == str(destination)
    assert source.read_text() == "simulation output"
    assert destination.read_text() == "simulation output"


@pytest.mark.parametrize("name", ["destination.txt", "x" * 249], ids=["ordinary", "long"])
def test_replace_file_replaces_distinct_destination(tmp_path, name):
    source = tmp_path / "source.txt"
    destination = tmp_path / name
    source.write_text("new")
    destination.write_text("old")
    runtime.replace_file_cross_device(source, destination)
    assert not source.exists()
    assert destination.read_text() == "new"
    assert set(tmp_path.iterdir()) == {destination}


def test_replace_file_copies_symlink_target_metadata_and_unlinks_only_link(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"new\x00data")
    target.chmod(0o751)
    os.utime(target, ns=(1_600_000_000_000_000_000, 1_600_000_000_123_456_789))
    original = target.stat()
    source = tmp_path / "source"
    source.symlink_to(target)
    destination = tmp_path / "destination"
    runtime.replace_file_cross_device(source, destination)
    assert set(tmp_path.iterdir()) == {target, destination}
    assert not destination.is_symlink()
    assert destination.read_bytes() == target.read_bytes() == b"new\x00data"
    assert stat.S_IMODE(destination.stat().st_mode) == stat.S_IMODE(original.st_mode)
    assert destination.stat().st_mtime_ns == original.st_mtime_ns


@pytest.mark.parametrize("when", ["fsync", "after_publish"])
@pytest.mark.parametrize("replacement", ["file", "symlink", "target"])
def test_replace_file_preserves_replaced_source(tmp_path, monkeypatch, when, replacement):
    source = tmp_path / "source"
    path = tmp_path / "target" if replacement == "target" else source
    destination = tmp_path / "destination"
    moved = tmp_path / "moved"
    path.write_bytes(b"new")
    if path != source:
        source.symlink_to(path)
    destination.write_bytes(b"old")
    replace = os.replace

    def swap(*args):
        if when == "after_publish":
            replace(*args)
        path.rename(moved)
        if replacement == "symlink":
            path.symlink_to(moved)
        else:
            path.write_bytes(b"keep")

    monkeypatch.setattr(os, "fsync" if when == "fsync" else "replace", swap)
    with pytest.raises(OSError, match="replaced"):
        runtime.replace_file_cross_device(source, destination)
    if replacement == "symlink":
        assert source.is_symlink() and source.samefile(moved)
    else:
        assert source.read_bytes() == b"keep"
    assert moved.read_bytes() == b"new"
    assert destination.read_bytes() == (b"old" if when == "fsync" else b"new")
    assert set(tmp_path.iterdir()) == {source, path, moved, destination}


def test_atomic_output_file_creation_mode_respects_umask(tmp_path):
    previous = os.umask(0o027)
    try:
        for mode, expected in [(None, 0o600), (0o666, 0o640)]:
            destination = tmp_path / str(expected)
            with runtime.atomic_output_file(destination, creation_mode=mode) as (fd, staged):
                assert Path(staged).parent == tmp_path
                assert stat.S_IMODE(os.fstat(fd).st_mode) == expected
                os.write(fd, b"new")
            assert destination.read_bytes() == b"new"
            assert stat.S_IMODE(destination.stat().st_mode) == expected
    finally:
        os.umask(previous)


@pytest.mark.parametrize("interrupt", [False, True])
def test_atomic_output_file_creation_mode_preserves_replaced_stage(tmp_path, interrupt):
    destination = tmp_path / "output"
    destination.write_bytes(b"old")
    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        with runtime.atomic_output_file(destination, creation_mode=0o666) as (fd, staged):
            os.write(fd, b"partial")
            stage = Path(staged)
            stage.rename(tmp_path / "moved")
            stage.write_bytes(b"keep")
            if interrupt:
                raise KeyboardInterrupt
    assert stage.read_bytes() == b"keep"
    assert destination.read_bytes() == b"old"


@pytest.mark.parametrize("write", [resource_cache.atomic_write_text, output_manifest._write_text_atomic])
def test_atomic_text_write_accepts_long_destination(tmp_path, write):
    destination = tmp_path / ("x" * 249)
    destination.write_text("old")
    destination.chmod(0o640)
    mode = destination.stat().st_mode
    write(destination, "café\n")
    assert destination.read_text(encoding="utf-8") == "café\n"
    if write is output_manifest._write_text_atomic:
        assert destination.stat().st_mode == mode
    assert set(tmp_path.iterdir()) == {destination}


@pytest.mark.parametrize("replacement, interrupt", [
    (None, True), ("file", False), ("file", True), ("symlink", False), ("directory", True),
])
@pytest.mark.parametrize("write", [
    runtime.replace_file_cross_device,
    resource_cache.atomic_write_text,
    output_manifest._write_text_atomic,
])
def test_atomic_write_preserves_replacements_and_fsync_errors(tmp_path, monkeypatch, write, replacement, interrupt):
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    moved = tmp_path / "moved"
    source.write_text("new")
    destination.write_text("old")
    descriptors = []
    error = KeyboardInterrupt("fsync interrupted")

    def on_fsync(fd):
        descriptors.append(fd)
        if replacement:
            stage, = tmp_path.glob(".csubst-*.tmp")
            assert os.path.samestat(stage.lstat(), os.fstat(fd))
            stage.rename(moved)
            if replacement == "symlink":
                stage.symlink_to(moved)
            elif replacement == "directory":
                stage.mkdir()
            else:
                stage.write_bytes(b"keep")
        if interrupt:
            raise error

    monkeypatch.setattr(os, "fsync", on_fsync)
    with pytest.raises(KeyboardInterrupt if interrupt else OSError) as failure:
        if write is runtime.replace_file_cross_device:
            write(source, destination)
        else:
            write(destination, "new")
    if interrupt:
        assert failure.value is error

    fd, = descriptors
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF
    assert source.read_text() == "new"
    assert destination.read_text() == "old"
    if not replacement:
        assert set(tmp_path.iterdir()) == {source, destination}
        return
    stage, = tmp_path.glob(".csubst-*.tmp")
    assert moved.read_bytes() == b"new"
    if replacement == "symlink":
        assert stage.is_symlink() and stage.samefile(moved)
    elif replacement == "directory":
        assert stage.is_dir()
    else:
        assert stage.read_bytes() == b"keep"


@pytest.mark.parametrize("write", [runtime.replace_file_cross_device, output_manifest._write_text_atomic])
@pytest.mark.parametrize("path_only", [False, True])
def test_atomic_write_does_not_modify_redirected_stage(tmp_path, monkeypatch, write, path_only):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    foreign = tmp_path / "foreign"
    source.write_bytes(b"new")
    destination.write_bytes(b"old")
    destination.chmod(0o640)
    foreign.write_bytes(b"keep")
    foreign.chmod(0o600)
    original = foreign.stat()
    mkstemp = runtime.tempfile.mkstemp

    def redirect(**kwargs):
        fd, name = mkstemp(**kwargs)
        stage = Path(name)
        stage.rename(tmp_path / "moved")
        stage.symlink_to(foreign)
        return fd, name

    monkeypatch.setattr(runtime.tempfile, "mkstemp", redirect)
    if path_only:
        monkeypatch.setattr(os, "supports_fd", set())
    with pytest.raises(OSError, match="replaced"):
        if write is runtime.replace_file_cross_device:
            write(source, destination)
        else:
            write(destination, "new")
    stage, = tmp_path.glob(".csubst-*.tmp")
    assert stage.is_symlink() and stage.samefile(foreign)
    assert foreign.read_bytes() == b"keep"
    assert foreign.stat().st_mode == original.st_mode
    assert foreign.stat().st_mtime_ns == original.st_mtime_ns
    assert source.read_bytes() == b"new"
    assert destination.read_bytes() == b"old"


@pytest.mark.parametrize("error_type", [BrokenPipeError, KeyboardInterrupt])
@pytest.mark.parametrize("requires_kill", [False, True])
def test_subprocess_tee_reaps_child_on_output_failure(monkeypatch, error_type, requires_kill):
    class Child:
        stdout = io.StringIO("child output\n")
        terminated = False
        killed = False
        reaped = False

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            if requires_kill and not self.killed:
                raise subprocess.TimeoutExpired("child", timeout)
            self.reaped = True
            return -9 if self.killed else -15

    child = Child()
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: child)

    def fail_output(*args, **kwargs):
        raise error_type("output interrupted")

    monkeypatch.setattr("builtins.print", fail_output)
    with pytest.raises(error_type, match="output interrupted"):
        runtime.run_subprocess_tee(["child"])
    assert child.terminated
    assert child.killed == requires_kill
    assert child.reaped
    assert child.stdout.closed


def test_subprocess_tee_reaps_real_child_on_output_failure(monkeypatch):
    popen = subprocess.Popen
    children = []

    def start(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    def fail_output(*args, **kwargs):
        raise BrokenPipeError("closed output")

    monkeypatch.setattr(runtime.subprocess, "Popen", start)
    monkeypatch.setattr("builtins.print", fail_output)
    try:
        with pytest.raises(BrokenPipeError, match="closed output"):
            runtime.run_subprocess_tee([
                sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)",
            ])
        assert children[0].poll() is not None
        assert children[0].stdout.closed
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()


@pytest.mark.parametrize("exit_code", [0, 7])
def test_subprocess_tee_forwards_output_and_exit_status(exit_code, capsys):
    result = runtime.run_subprocess_tee([
        sys.executable, "-c",
        "import os,sys; os.write(1,b'out\\n'); os.write(2,b'err\\xff\\n'); sys.exit({})".format(exit_code),
    ])
    assert result == exit_code
    assert capsys.readouterr().out == "out\nerr\ufffd\n"
