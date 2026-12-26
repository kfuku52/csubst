import errno
import hashlib
import json
import math
import os
import re
import shutil
import socket
import stat
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager, suppress

from csubst import output_safety, runtime


LOCK_FORMAT = "csubst-lock-v1"
MANIFEST_FORMAT = "csubst-resource-v1"
DEFAULT_LOCK_POLL_SECONDS = 5.0
DEFAULT_LOCK_TIMEOUT_SECONDS = 3600.0
DEFAULT_LOCK_HEARTBEAT_SECONDS = 60.0
DEFAULT_LOCK_STALE_SECONDS = 900.0
RESOURCE_MANIFEST_NAME = "csubst-resource.json"


def resolve_cache_dir(cache_dir=None):
    raw = "" if cache_dir is None else str(cache_dir).strip()
    if raw == "":
        raw = str(os.environ.get("CSUBST_CACHE_DIR", "")).strip()
    if raw == "":
        xdg_cache_home = str(os.environ.get("XDG_CACHE_HOME", "")).strip()
        if xdg_cache_home != "":
            raw = os.path.join(xdg_cache_home, "csubst")
        else:
            raw = os.path.join(os.path.expanduser("~"), ".cache", "csubst")
    return os.path.realpath(os.path.expanduser(raw))


def _sanitize_resource_name(value):
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("._-")
    return normalized or "resource"


def resolve_resource_lock_path(resource_id, cache_dir=None):
    resource_txt = str(resource_id).strip()
    digest = hashlib.sha256(resource_txt.encode("utf-8")).hexdigest()[:16]
    name = _sanitize_resource_name(resource_txt)[:80]
    return os.path.join(resolve_cache_dir(cache_dir), "locks", "{}-{}.lock".format(name, digest))


def resolve_path_lock_path(path, lock_label=None):
    target_path = os.path.realpath(os.path.expanduser(str(path)))
    parent = os.path.dirname(target_path) or "."
    base = os.path.basename(target_path)
    label = base if lock_label is None else str(lock_label)
    digest = hashlib.sha256(target_path.encode("utf-8")).hexdigest()[:16]
    name = _sanitize_resource_name(label)[:80]
    return os.path.join(parent, ".csubst-locks", "{}-{}.lock".format(name, digest))


def _assert_regular_file_or_absent(path, label="Path"):
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(path_stat.st_mode):
        raise IsADirectoryError("{} exists but is not a regular file: {}".format(label, path))


def _resolve_local_boot_id():
    path = "/proc/sys/kernel/random/boot_id"
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            value = handle.readline().strip()
    except OSError:
        return None
    return value or None


def _build_lock_metadata(owner_token):
    return {
        "format": LOCK_FORMAT,
        "owner_token": str(owner_token),
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "boot_id": _resolve_local_boot_id(),
        "created_at": time.time(),
    }


def _read_lock_metadata(lock_path):
    try:
        with open(lock_path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(value, dict):
        return None
    return value


def _describe_lock_owner(metadata):
    if not isinstance(metadata, dict):
        return "owner=unknown"
    parts = []
    if metadata.get("hostname"):
        parts.append("host={}".format(metadata["hostname"]))
    if metadata.get("pid"):
        parts.append("pid={}".format(metadata["pid"]))
    created_at = metadata.get("created_at")
    if isinstance(created_at, (float, int)):
        parts.append("created_at={:.0f}".format(created_at))
    return ", ".join(parts) if parts else "owner=unknown"


def _check_lock_ownership(lock_path, original, owner_token):
    if not os.path.samestat(original, os.lstat(lock_path)) or not _lock_is_owned(lock_path, owner_token):
        raise OSError(f"Lock ownership lost during setup: {lock_path}")


def _remove_failed_lock(lock_path, original, owner_token, pending):
    if pending is None:
        _check_lock_ownership(lock_path, original, owner_token)
    else:
        # Before flush, only an empty file or a prefix of our write is ours to remove.
        if not os.path.samestat(original, os.lstat(lock_path)):
            return
        with open(lock_path, encoding="utf-8") as handle:
            if not pending.startswith(handle.read(len(pending) + 1)):
                return
    os.remove(lock_path)


def _try_create_lock(lock_path, owner_token, heartbeat_seconds):
    """Return the running heartbeat, or None if another process holds the lock."""
    _assert_regular_file_or_absent(lock_path, label="Lock path")
    original = None
    pending = ""
    heartbeat = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return None
    try:
        try:
            original = os.fstat(fd)
            with os.fdopen(fd, mode="w", encoding="utf-8", closefd=False) as handle:
                pending = json.dumps(_build_lock_metadata(owner_token), sort_keys=True) + "\n"
                handle.write(pending)
                handle.flush()
                pending = None
                os.fsync(handle.fileno())
        except BaseException:
            if original is None:  # The first fstat itself was interrupted.
                with suppress(OSError, KeyboardInterrupt):
                    original = os.fstat(fd)
            with suppress(OSError):
                os.close(fd)
            raise
        os.close(fd)
        _check_lock_ownership(lock_path, original, owner_token)
        heartbeat = _start_heartbeat(
            lock_path=lock_path, owner_token=owner_token, interval_seconds=heartbeat_seconds,
        )
        _check_lock_ownership(lock_path, original, owner_token)
        return heartbeat
    except BaseException:
        if heartbeat is not None:
            with suppress(OSError, RuntimeError):
                _stop_heartbeat(heartbeat, heartbeat_seconds)
        if original is not None:
            with suppress(OSError, UnicodeDecodeError):
                _remove_failed_lock(lock_path, original, owner_token, pending)
        raise


def _is_process_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ESRCH:
            return False
        return True
    return True


def _is_same_host_and_boot(metadata):
    if not isinstance(metadata, dict):
        return False
    if metadata.get("hostname") != socket.gethostname():
        return False
    owner_boot_id = metadata.get("boot_id")
    local_boot_id = _resolve_local_boot_id()
    return bool(owner_boot_id and local_boot_id and owner_boot_id == local_boot_id)


def _lock_is_owned(lock_path, owner_token):
    metadata = _read_lock_metadata(lock_path)
    return isinstance(metadata, dict) and metadata.get("owner_token") == owner_token


def _start_heartbeat(lock_path, owner_token, interval_seconds):
    interval_seconds = float(interval_seconds)
    if interval_seconds <= 0:
        raise ValueError("heartbeat_seconds must be > 0.")
    stop_event = threading.Event()

    def heartbeat():
        while not stop_event.wait(interval_seconds):
            try:
                if not _lock_is_owned(lock_path, owner_token):
                    return
                os.utime(lock_path, None)
            except OSError:
                return

    thread = threading.Thread(target=heartbeat, name="csubst-resource-lock-heartbeat", daemon=True)
    try:
        thread.start()
        return stop_event, thread
    except BaseException:
        # start() can be interrupted after the worker has begun.
        with suppress(RuntimeError):  # Cannot join a thread that never started.
            _stop_heartbeat((stop_event, thread), interval_seconds)
        raise


def _stop_heartbeat(heartbeat, heartbeat_seconds):
    heartbeat_stop, heartbeat_thread = heartbeat
    heartbeat_stop.set()
    heartbeat_thread.join(timeout=max(1.0, float(heartbeat_seconds) * 2.0))


def _release_lock(lock_path, owner_token, heartbeat, heartbeat_seconds):
    try:
        _stop_heartbeat(heartbeat, heartbeat_seconds)
    finally:
        if os.path.lexists(lock_path):
            _assert_regular_file_or_absent(lock_path, label="Lock path")
            if _lock_is_owned(lock_path, owner_token):
                os.remove(lock_path)


def _break_stale_lock_if_needed(lock_path, lock_label, stale_seconds):
    if not os.path.lexists(lock_path):
        return False
    _assert_regular_file_or_absent(lock_path, label="{} lock path".format(lock_label))
    try:
        stat_before = os.stat(lock_path)
    except FileNotFoundError:
        return False
    metadata = _read_lock_metadata(lock_path)
    stale_reason = None
    try:
        owner_pid = int(metadata.get("pid")) if isinstance(metadata, dict) else None
    except (TypeError, ValueError):
        owner_pid = None
    same_host_process = _is_same_host_and_boot(metadata) and owner_pid is not None and owner_pid > 0
    if same_host_process:
        if not _is_process_alive(owner_pid):
            stale_reason = "same-host owner PID {} is not running".format(owner_pid)
    elif float(stale_seconds) > 0:
        heartbeat_age = time.time() - stat_before.st_mtime
        if heartbeat_age > float(stale_seconds):
            stale_reason = "heartbeat expired after {:.0f} sec".format(heartbeat_age)
    if stale_reason is None:
        return False
    try:
        stat_now = os.stat(lock_path)
    except FileNotFoundError:
        return False
    if (
        stat_before.st_ino != stat_now.st_ino
        or stat_before.st_size != stat_now.st_size
        or stat_before.st_mtime_ns != stat_now.st_mtime_ns
    ):
        return False
    try:
        os.remove(lock_path)
    except FileNotFoundError:
        return False
    print("Removed stale {} lock: {} ({})".format(lock_label, lock_path, stale_reason), flush=True)
    return True


@contextmanager
def acquire_exclusive_lock(
    lock_path,
    lock_label="resource",
    poll_seconds=DEFAULT_LOCK_POLL_SECONDS,
    timeout_seconds=DEFAULT_LOCK_TIMEOUT_SECONDS,
    heartbeat_seconds=DEFAULT_LOCK_HEARTBEAT_SECONDS,
    stale_seconds=DEFAULT_LOCK_STALE_SECONDS,
):
    poll_seconds = float(poll_seconds)
    timeout_seconds = float(timeout_seconds)
    heartbeat_seconds = float(heartbeat_seconds)
    stale_seconds = float(stale_seconds)
    if (not math.isfinite(poll_seconds)) or poll_seconds <= 0:
        raise ValueError("poll_seconds must be > 0.")
    if (not math.isfinite(timeout_seconds)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0.")
    if (
        (not math.isfinite(heartbeat_seconds))
        or (not math.isfinite(stale_seconds))
        or heartbeat_seconds <= 0
        or stale_seconds <= heartbeat_seconds
    ):
        raise ValueError("stale_seconds must be greater than heartbeat_seconds.")
    lock_path = os.path.abspath(os.path.expanduser(str(lock_path)))
    _assert_regular_file_or_absent(lock_path, label="{} lock path".format(lock_label))
    lock_dir = os.path.dirname(lock_path)
    if os.path.exists(lock_dir) and (not os.path.isdir(lock_dir)):
        raise NotADirectoryError("Lock parent path exists but is not a directory: {}".format(lock_dir))
    os.makedirs(lock_dir, exist_ok=True)
    owner_token = uuid.uuid4().hex
    wait_start = time.monotonic()
    reported_wait = False
    while True:
        heartbeat = _try_create_lock(lock_path, owner_token, heartbeat_seconds)
        if heartbeat is not None:
            try:
                yield lock_path
            finally:
                _release_lock(lock_path, owner_token, heartbeat, heartbeat_seconds)
            return
        _assert_regular_file_or_absent(lock_path, label="{} lock path".format(lock_label))
        if _break_stale_lock_if_needed(lock_path, lock_label=lock_label, stale_seconds=stale_seconds):
            continue
        if not reported_wait:
            print(
                "Another process holds {}. Waiting for lock release: {} ({})".format(
                    lock_label,
                    lock_path,
                    _describe_lock_owner(_read_lock_metadata(lock_path)),
                ),
                flush=True,
            )
            reported_wait = True
        elapsed = time.monotonic() - wait_start
        if elapsed >= timeout_seconds:
            raise TimeoutError(
                "Timed out after {:.1f} sec waiting for {} lock: {} ({})".format(
                    timeout_seconds,
                    lock_label,
                    lock_path,
                    _describe_lock_owner(_read_lock_metadata(lock_path)),
                )
            )
        time.sleep(min(poll_seconds, max(0.0, timeout_seconds - elapsed)))


def atomic_write_text(path, text, encoding="utf-8", *, mutable_input_label=None):
    path = os.path.abspath(os.path.expanduser(str(path)))
    output_safety.validate_destination(path, mutable_input_label=mutable_input_label)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    with runtime.atomic_output_file(path) as (fd, _):
        with os.fdopen(fd, mode="w", encoding=encoding, closefd=False) as handle:
            handle.write(str(text))
            handle.flush()
            os.fsync(handle.fileno())
        output_safety.validate_destination(path, mutable_input_label=mutable_input_label)
    return path


def atomic_write_json(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    return atomic_write_text(path=path, text=payload)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, mode="rb") as handle:
        while True:
            chunk = handle.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_required_files(root_dir, required_files, expected_files=None, verify_hashes=True):
    root_dir = os.path.abspath(str(root_dir))
    if os.path.islink(root_dir):
        raise FileNotFoundError("Resource directory should not be a symbolic link: {}".format(root_dir))
    real_root_dir = os.path.realpath(root_dir)
    expected_files = {} if expected_files is None else dict(expected_files)
    file_records = {}
    for relative_path in required_files:
        relative_path = str(relative_path).replace("\\", "/")
        if relative_path.startswith("/") or ".." in relative_path.split("/"):
            raise ValueError("Unsafe resource-relative path: {}".format(relative_path))
        path = os.path.join(root_dir, *relative_path.split("/"))
        try:
            is_contained = os.path.commonpath(
                [os.path.realpath(path), real_root_dir]
            ) == real_root_dir
        except ValueError:
            is_contained = False
        if (not is_contained) or os.path.islink(path) or (not os.path.isfile(path)):
            raise FileNotFoundError("Required resource file was not found: {}".format(path))
        size = int(os.path.getsize(path))
        expected = expected_files.get(relative_path, {})
        if ("size" in expected) and size != int(expected["size"]):
            raise ValueError(
                "Resource file size mismatch for {}: expected {}, got {}".format(
                    relative_path, expected["size"], size
                )
            )
        checksum = sha256_file(path)
        if verify_hashes and expected.get("sha256") and checksum != str(expected["sha256"]).lower():
            raise ValueError("Resource SHA-256 mismatch for {}".format(relative_path))
        file_records[relative_path] = {"size": size, "sha256": checksum}
    return file_records


def _read_resource_manifest(path):
    original = os.lstat(path)
    if not stat.S_ISREG(original.st_mode):
        return None
    # The entry can become a symlink or FIFO between lstat and open.
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(original, opened):
            return None
        if not nofollow:
            # A new symlink could still point at the original inode.
            runtime._check_file_identity(path, opened)
        with os.fdopen(fd, encoding="utf-8", closefd=False) as handle:
            manifest = json.load(handle)
        runtime._check_file_identity(path, opened)
        return manifest
    finally:
        os.close(fd)


def is_directory_resource_ready(
    resource_dir, resource_id, verify_hashes=False, *, required_files=None, expected_files=None,
):
    """Check the manifest and current requirements before reusing a resource.

    Expected sizes always apply; expected checksums apply when verify_hashes
    is enabled. A manifest alone must not override the caller's requirements.
    """
    resource_dir = os.path.abspath(str(resource_dir))
    real_resource_dir = os.path.realpath(resource_dir)
    if os.path.islink(resource_dir):
        return False
    manifest_path = os.path.join(resource_dir, RESOURCE_MANIFEST_NAME)
    try:
        manifest = _read_resource_manifest(manifest_path)
    except (OSError, ValueError, TypeError, RecursionError):
        return False
    if not isinstance(manifest, dict):
        return False
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("resource_id") != str(resource_id):
        return False
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        return False
    if required_files is not None:
        required = {str(path).replace("\\", "/") for path in required_files}
        if not required.issubset(files):
            return False
    expected_files = {} if expected_files is None else expected_files
    for relative_path, record in files.items():
        if not isinstance(record, dict):
            return False
        relative_path = str(relative_path).replace("\\", "/")
        if relative_path.startswith("/") or ".." in relative_path.split("/"):
            return False
        path = os.path.join(resource_dir, *relative_path.split("/"))
        try:
            is_contained = os.path.commonpath(
                [os.path.realpath(path), real_resource_dir]
            ) == real_resource_dir
        except ValueError:
            is_contained = False
        if (not is_contained) or os.path.islink(path) or (not os.path.isfile(path)):
            return False
        try:
            size = int(os.path.getsize(path))
            expected = expected_files.get(relative_path, {})
            if size != int(record.get("size", -1)):
                return False
            if "size" in expected and size != int(expected["size"]):
                return False
            if verify_hashes:
                checksum = sha256_file(path)
                if checksum != str(record.get("sha256", "")).lower():
                    return False
                if expected.get("sha256") and checksum != str(expected["sha256"]).lower():
                    return False
        except (OSError, TypeError, ValueError, OverflowError):
            return False
    return True


@contextmanager
def _pinned_directory(path):
    original = os.lstat(path)
    if not stat.S_ISDIR(original.st_mode):
        raise NotADirectoryError("Resource path exists but is not a directory: {}".format(path))
    fd = None
    try:
        # Keep the inode from being reused if the directory is removed and recreated.
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
            if not os.path.samestat(original, os.fstat(fd)):
                raise OSError(f"Resource directory replaced: {path}")
        yield original, fd
    finally:
        if fd is not None:
            with suppress(OSError):
                os.close(fd)


def _remove_owned_directory(path, original, fd, staging_stat):
    with suppress(OSError):
        runtime._check_file_identity(os.path.dirname(path), staging_stat)
        runtime._check_file_identity(path, original)
        if fd is not None and runtime._RMTREE_SUPPORTS_DIR_FD:
            shutil.rmtree(".", dir_fd=fd, ignore_errors=True)
            runtime._rmdir_if_unchanged(path, original)
        else:
            shutil.rmtree(path, ignore_errors=True)


def _move_directory(src, dst, original):
    runtime._check_file_identity(src, original)
    # Under the resource lock, reject even an empty directory that replace could overwrite.
    try:
        os.lstat(dst)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(f"Resource destination occupied: {dst}")
    os.replace(src, dst)


@contextmanager
def _backup_resource(resource_dir, backup, original, fd, staging_stat):
    stage_parent = os.path.dirname(backup)
    runtime._check_file_identity(stage_parent, staging_stat)
    try:
        _move_directory(resource_dir, backup, original)
        yield
    except BaseException as error:
        # Either rename may have taken effect before an interrupt was raised.
        try:
            runtime._check_file_identity(stage_parent, staging_stat)
            if os.path.lexists(backup):
                _move_directory(backup, resource_dir, original)
        except BaseException as rollback_error:
            raise error from rollback_error
        raise
    _remove_owned_directory(backup, original, fd, staging_stat)


def ensure_directory_resource(
    resource_id,
    resource_dir,
    populate,
    required_files,
    manifest_metadata=None,
    expected_files=None,
    cache_dir=None,
    no_download=False,
    verify_existing=False,
    poll_seconds=DEFAULT_LOCK_POLL_SECONDS,
    timeout_seconds=DEFAULT_LOCK_TIMEOUT_SECONDS,
):
    resource_id = str(resource_id)
    poll_seconds = float(poll_seconds)
    timeout_seconds = float(timeout_seconds)
    if (not math.isfinite(poll_seconds)) or poll_seconds <= 0:
        raise ValueError("poll_seconds must be > 0.")
    if (not math.isfinite(timeout_seconds)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0.")
    resource_dir = os.path.abspath(os.path.expanduser(str(resource_dir)))
    managed_cache_dir = resolve_cache_dir(cache_dir)
    real_resource_dir = os.path.realpath(resource_dir)
    try:
        is_managed_path = (
            real_resource_dir != managed_cache_dir
            and os.path.commonpath([real_resource_dir, managed_cache_dir]) == managed_cache_dir
        )
    except ValueError:
        is_managed_path = False
    if not is_managed_path:
        raise ValueError("Managed resource path should be inside the CSUBST cache directory: {}".format(resource_dir))
    required_files = tuple(required_files)

    def is_ready():
        return is_directory_resource_ready(
            resource_dir, resource_id, verify_hashes=verify_existing,
            required_files=required_files, expected_files=expected_files,
        )

    if is_ready():
        return resource_dir
    if no_download:
        raise FileNotFoundError(
            "Required resource is not available locally and automatic download is disabled: {}".format(resource_dir)
        )
    lock_path = resolve_resource_lock_path(resource_id=resource_id, cache_dir=cache_dir)
    with acquire_exclusive_lock(
        lock_path=lock_path,
        lock_label="{} download".format(resource_id),
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
    ):
        if is_ready():
            return resource_dir
        parent = os.path.dirname(resource_dir)
        os.makedirs(parent, exist_ok=True)
        stage_parent = os.path.join(parent, ".csubst-staging")
        os.makedirs(stage_parent, exist_ok=True)
        prefix = _sanitize_resource_name(resource_id)
        with ExitStack() as stack:
            # A redirected parent can still expose the original stage inode.
            staging_stat, _ = stack.enter_context(_pinned_directory(stage_parent))
            stage_dir = tempfile.mkdtemp(prefix=f"{prefix}-", dir=stage_parent)
            staged, fd = stack.enter_context(_pinned_directory(stage_dir))
            stack.callback(_remove_owned_directory, stage_dir, staged, fd, staging_stat)
            populate(stage_dir)
            runtime._check_file_identity(stage_parent, staging_stat)
            file_records = validate_required_files(
                root_dir=stage_dir,
                required_files=required_files,
                expected_files=expected_files,
                verify_hashes=True,
            )
            manifest = {
                "format": MANIFEST_FORMAT,
                "resource_id": resource_id,
                "created_at": time.time(),
                "files": file_records,
                "metadata": {} if manifest_metadata is None else dict(manifest_metadata),
            }
            runtime._check_file_identity(stage_parent, staging_stat)
            runtime._check_file_identity(stage_dir, staged)
            atomic_write_json(os.path.join(stage_dir, RESOURCE_MANIFEST_NAME), manifest)
            if os.path.lexists(resource_dir):
                previous, previous_fd = stack.enter_context(_pinned_directory(resource_dir))
                if is_ready():
                    return resource_dir
                backup = os.path.join(stage_parent, f"{prefix[:80]}-{uuid.uuid4().hex}.previous")
                stack.enter_context(_backup_resource(resource_dir, backup, previous, previous_fd, staging_stat))
            runtime._check_file_identity(stage_parent, staging_stat)
            _move_directory(stage_dir, resource_dir, staged)
    return resource_dir
