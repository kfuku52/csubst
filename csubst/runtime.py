import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
import weakref
from collections.abc import MutableMapping
from contextlib import ExitStack, contextmanager, suppress
from types import MappingProxyType

from csubst import output_safety, tsv


_RUN_TMPDIR_ENV = "CSUBST_RUN_TMPDIR"
_RUN_TMPDIR_PREFIX = ".csubst_tmp_"
_RMTREE_SUPPORTS_DIR_FD = sys.version_info >= (3, 11) and shutil.rmtree.avoids_symlink_attacks
_owned_tempdirs: dict[tuple[int, str], tuple[os.stat_result, int | None]] = {}
_DEFAULT_OUTPUT_DIR = "."
_DEFAULT_OUTPUT_PREFIX = "csubst"
_DEFAULT_IQTREE_OUTDIR = "csubst_iqtree"
_DEFAULT_SITE_LOG_DIR = "csubst_sites"
_MISSING = object()
_NATIVE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def format_byte_size(num_bytes):
    size = num_bytes
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if size < 1024 or unit == 'TiB':
            return f'{size:,.0f} B' if unit == 'B' else f'{size:,.2f} {unit}'
        size /= 1024


def configure_native_threads(num_threads=1):
    """Set native-library thread limits before NumPy/SciPy are imported."""

    num_threads = int(num_threads)
    if num_threads < 1:
        raise ValueError("--blas_threads should be >= 1.")
    for variable_name in _NATIVE_THREAD_ENV_VARS:
        os.environ[variable_name] = str(num_threads)
    return num_threads


class RunContext(MutableMapping):
    def __init__(self, config=None, state=None):
        self._config = dict(config or {})
        self._state = dict(state or {})

    @property
    def config(self):
        return MappingProxyType(self._config)

    @property
    def runtime_state(self):
        return self._state

    def __getitem__(self, key):
        if key in self._state:
            return self._state[key]
        return self._config[key]

    def __setitem__(self, key, value):
        self._state[key] = value

    def __delitem__(self, key):
        if key in self._state:
            del self._state[key]
            return
        if key in self._config:
            del self._config[key]
            return
        raise KeyError(key)

    def __iter__(self):
        seen = set()
        for key in self._state.keys():
            seen.add(key)
            yield key
        for key in self._config.keys():
            if key not in seen:
                yield key

    def __len__(self):
        return len(set(self._state.keys()).union(set(self._config.keys())))

    def __contains__(self, key):
        return (key in self._state) or (key in self._config)

    def copy(self):
        out = dict(self._config)
        out.update(self._state)
        return out

    def pop(self, key, default=_MISSING):
        if key in self._state:
            return self._state.pop(key)
        if key in self._config:
            return self._config.pop(key)
        if default is not _MISSING:
            return default
        raise KeyError(key)

    def setdefault(self, key, default=None):
        if key in self:
            return self[key]
        self[key] = default
        return default


def ensure_run_context(g):
    if isinstance(g, RunContext):
        return g
    return RunContext(config=g)


def _normalize_outdir(value):
    if value is None:
        value = _DEFAULT_OUTPUT_DIR
    outdir = str(value).strip()
    if outdir == "":
        raise ValueError("--outdir should be non-empty.")
    return os.path.abspath(outdir)


def _normalize_output_prefix(value):
    if value is None:
        value = _DEFAULT_OUTPUT_PREFIX
    prefix = str(value).strip()
    if prefix == "":
        raise ValueError("--output_prefix should be non-empty.")
    if prefix != os.path.basename(prefix):
        raise ValueError("--output_prefix should be a file-name stem, not a path.")
    return prefix


def ensure_output_layout(g, create_dir=False):
    outdir = _normalize_outdir(g.get("outdir", _DEFAULT_OUTPUT_DIR))
    prefix = _normalize_output_prefix(g.get("output_prefix", _DEFAULT_OUTPUT_PREFIX))
    log_file = str(g.get("log_file", "")).strip()
    if log_file == "":
        log_file = os.path.join(outdir, prefix + ".log")
    elif not os.path.isabs(log_file):
        log_file = os.path.join(outdir, log_file)
    log_file = os.path.abspath(log_file)
    if create_dir:
        os.makedirs(outdir, exist_ok=True)
        log_dir = os.path.dirname(log_file)
        if log_dir != "":
            os.makedirs(log_dir, exist_ok=True)
    g["outdir"] = outdir
    g["output_prefix"] = prefix
    g["log_file"] = log_file
    return g


def _normalize_iqtree_outdir(value):
    if value is None:
        value = _DEFAULT_IQTREE_OUTDIR
    outdir = str(value).strip()
    if outdir == "":
        raise ValueError("--iqtree_outdir should be non-empty.")
    return os.path.abspath(outdir)


def ensure_iqtree_layout(g, create_dir=False):
    iqtree_outdir = _normalize_iqtree_outdir(g.get("iqtree_outdir", _DEFAULT_IQTREE_OUTDIR))
    if create_dir:
        os.makedirs(iqtree_outdir, exist_ok=True)
    g["iqtree_outdir"] = iqtree_outdir
    return g


def validate_compressed_iqtree_fit(g, *, all_exist=None):
    """A supplied .gz tree cannot be an output of an inferred or repeated fit."""
    path = os.fsdecode(g.get("iqtree_treefile") or "")
    if not path.lower().endswith(".gz") or g.get("subcommand") == "doctor":
        return
    message = (
        f'Compressed --iqtree_treefile "{path}" requires a complete explicit fit '
        '(--iqtree_state, --iqtree_rate, --iqtree_iqtree, --iqtree_log) and --iqtree_redo no. '
        'For a new fit, omit the intermediate file options.'
    )
    if g.get("iqtree_redo") or all_exist is False:
        raise ValueError(message)
    for suffix in ("treefile", "state", "rate", "iqtree", "log"):
        key = "iqtree_" + suffix
        value = g.get(key)
        if not value or os.fsdecode(value).strip().lower() in ("", "infer"):
            raise ValueError(message)
        if all_exist is None and not os.path.isfile(value):
            raise ValueError(f'--{key} is missing or not a regular file: {value}. {message}')


def default_site_log_path(base_dir=None, create_dir=False):
    if base_dir is None:
        base_dir = os.getcwd()
    site_log_dir = os.path.abspath(os.path.join(str(base_dir), _DEFAULT_SITE_LOG_DIR))
    if create_dir:
        os.makedirs(site_log_dir, exist_ok=True)
    return os.path.join(site_log_dir, _DEFAULT_OUTPUT_PREFIX + ".log")




def _get_iqtree_prefix_key(alignment_file, base_dir=None):
    alignment_txt = str(alignment_file).strip()
    if alignment_txt == "":
        raise ValueError("--alignment_file should be non-empty to infer IQ-TREE outputs.")
    if base_dir is None:
        base_dir = os.getcwd()
    base_dir_abs = os.path.abspath(os.path.expanduser(str(base_dir)))
    expanded_alignment = os.path.expanduser(alignment_txt)
    if os.path.isabs(expanded_alignment):
        alignment_abs = os.path.abspath(expanded_alignment)
    else:
        alignment_abs = os.path.abspath(os.path.join(base_dir_abs, expanded_alignment))
    base_name = os.path.basename(alignment_abs)
    safe_base = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base_name)
    if safe_base == "":
        safe_base = "alignment"
    try:
        relative_alignment = os.path.relpath(alignment_abs, start=base_dir_abs)
    except ValueError:
        relative_alignment = alignment_abs
    if (relative_alignment == os.pardir) or relative_alignment.startswith(os.pardir + os.sep):
        identity = os.path.normcase(alignment_abs)
    else:
        identity = os.path.normcase(relative_alignment)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return "{}.{}".format(safe_base, digest)


def infer_iqtree_output_prefix(
    alignment_file,
    iqtree_outdir=None,
    base_dir=None,
    create_dir=False,
):
    resolved_outdir = _normalize_iqtree_outdir(iqtree_outdir)
    if create_dir:
        os.makedirs(resolved_outdir, exist_ok=True)
    prefix_key = _get_iqtree_prefix_key(alignment_file=alignment_file, base_dir=base_dir)
    return os.path.join(resolved_outdir, prefix_key)


def output_path(g, suffix, separator="_", create_dir=False):
    outdir = _normalize_outdir(g.get("outdir", _DEFAULT_OUTPUT_DIR))
    prefix = _normalize_output_prefix(g.get("output_prefix", _DEFAULT_OUTPUT_PREFIX))
    suffix_txt = str(suffix).strip()
    if suffix_txt == "":
        file_name = prefix
    elif separator is None:
        file_name = suffix_txt
    else:
        file_name = prefix + str(separator) + suffix_txt
    path = os.path.join(outdir, file_name)
    output_safety.validate_destination(path)
    if create_dir:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def resolve_user_output_path(g, path, default_suffix=None, separator="_", create_dir=False):
    path_txt = "" if path is None else str(path).strip()
    if path_txt == "":
        if default_suffix is None:
            raise ValueError("A default output suffix is required when path is empty.")
        resolved = output_path(g=g, suffix=default_suffix, separator=separator, create_dir=create_dir)
    elif os.path.isabs(path_txt):
        resolved = path_txt
    else:
        outdir = _normalize_outdir(g.get("outdir", _DEFAULT_OUTPUT_DIR))
        resolved = os.path.join(outdir, path_txt)
    resolved = os.path.abspath(resolved)
    output_safety.validate_destination(resolved)
    if create_dir:
        parent = os.path.dirname(resolved)
        if parent != "":
            os.makedirs(parent, exist_ok=True)
    return resolved


def resolve_user_output_prefix(g, prefix, default_suffix=None, separator="_", create_dir=False):
    prefix_txt = "" if prefix is None else str(prefix).strip()
    if prefix_txt == "":
        if default_suffix is None:
            raise ValueError("A default output suffix is required when prefix is empty.")
        resolved = output_path(
            g=g,
            suffix=default_suffix,
            separator=separator,
            create_dir=create_dir,
        )
    elif os.path.isabs(prefix_txt):
        resolved = prefix_txt
    else:
        outdir = _normalize_outdir(g.get("outdir", _DEFAULT_OUTPUT_DIR))
        resolved = os.path.join(outdir, prefix_txt)
    resolved = os.path.abspath(resolved)
    if create_dir:
        parent = os.path.dirname(resolved)
        if parent != "":
            os.makedirs(parent, exist_ok=True)
    return resolved


def _configured_tempdir():
    configured = os.environ.get("CSUBST_TMPDIR", "").strip()
    return os.path.abspath(os.path.expanduser(configured)) if configured else None


def get_run_tempdir(create=False, base_dir=None):
    path = str(os.environ.get(_RUN_TMPDIR_ENV, "")).strip()
    if path != "":
        if create and (not os.path.isdir(path)):
            os.makedirs(path, exist_ok=True)
        return path
    if not create:
        return None
    if base_dir is None:
        base_dir = _configured_tempdir()
    if base_dir is not None:
        base_dir = os.path.abspath(base_dir)
        os.makedirs(base_dir, exist_ok=True)
    path = tempfile.mkdtemp(prefix=_RUN_TMPDIR_PREFIX, dir=base_dir)
    original = os.lstat(path)
    key = (os.getpid(), path)
    fd = None
    try:
        # Pin the inode until cleanup so rmdir followed by mkdir cannot reuse it.
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
            if not os.path.samestat(original, os.fstat(fd)):
                raise OSError(f"Run temporary directory replaced during creation: {path}")
        _owned_tempdirs[key] = original, fd
        os.environ[_RUN_TMPDIR_ENV] = path
    except BaseException:
        _owned_tempdirs.pop(key, None)
        try:
            _rmdir_if_unchanged(path, original)
        finally:
            _release_run_tempdir(path, fd)
        raise
    return path


def allocation_tempdir() -> str | None:
    """Prepare scratch space for one allocation without starting or owning a run."""
    directory = get_run_tempdir(create=False) or _configured_tempdir()
    if directory is None:
        return None  # Let tempfile choose its default directory.
    directory = os.path.abspath(directory)
    os.makedirs(directory, exist_ok=True)
    return directory


def _unlink_state_memmap(path, original, pid):
    if os.getpid() != pid:
        return
    with suppress(FileNotFoundError):
        if os.path.samestat(os.lstat(path), original):
            os.unlink(path)


def create_state_memmap(axis, dtype, mmap_name):
    """Keep a unique worker-reopenable file until the last mapping view is gone."""
    import numpy as np

    directory = allocation_tempdir()
    prefix = os.path.splitext(os.path.basename(mmap_name))[0] + "."
    with tempfile.NamedTemporaryFile(dir=directory, prefix=prefix, suffix=".mmap", delete=False) as scratch:
        path = scratch.name
        original = os.fstat(scratch.fileno())
        pid = os.getpid()
        try:
            print(f"Generating memory map: dtype={dtype}, axis={axis}, path={path}", flush=True)
            # Only workers reopen by name. The writer uses the exclusive handle.
            state = np.memmap(scratch, dtype=dtype, shape=axis, mode="w+")
            if not os.path.samestat(original, os.lstat(path)):
                raise OSError(f"State memory map replaced during allocation: {path}")
            weakref.finalize(state.base, _unlink_state_memmap, path, original, pid)
        except BaseException:
            _unlink_state_memmap(path, original, pid)
            raise
    return state


def temp_path(path):
    path_txt = str(path).strip()
    if path_txt == "":
        raise ValueError("Temporary path name should be non-empty.")
    if os.path.isabs(path_txt):
        return path_txt
    run_tmpdir = get_run_tempdir(create=False)
    if run_tmpdir is None:
        return path_txt
    return os.path.join(run_tmpdir, os.path.basename(path_txt))


def _rmdir_if_unchanged(path, original):
    with suppress(OSError):
        if os.path.samestat(original, os.lstat(path)):
            os.rmdir(path)


def _release_run_tempdir(path, fd):
    if fd is not None:
        os.close(fd)
    if get_run_tempdir() == path:
        os.environ.pop(_RUN_TMPDIR_ENV, None)


def _cleanup_owned_tempdir(path):
    original, fd = _owned_tempdirs.pop((os.getpid(), path), (None, None))
    try:
        with suppress(OSError):
            if original is None or not os.path.samestat(original, os.lstat(path)):
                return
            if fd is not None and _RMTREE_SUPPORTS_DIR_FD:
                # A path swap must not redirect recursion. "." can't itself be
                # removed, so check the name again before removing the root.
                shutil.rmtree(".", dir_fd=fd, ignore_errors=True)
                _rmdir_if_unchanged(path, original)
            else:
                shutil.rmtree(path, ignore_errors=True)
    finally:
        _release_run_tempdir(path, fd)


def cleanup_run_tempdir():
    _cleanup_owned_tempdir(get_run_tempdir())


def cleanup_legacy_temp_artifacts(base_dir=None, prefix="tmp.csubst."):
    """Retained as a compatibility no-op.

    Prefix-based cleanup cannot establish file ownership and may delete user
    data or another CSUBST process's files. Current runs are cleaned exclusively
    through ``run_tempdir_context``.
    """
    return []


@contextmanager
def run_tempdir_context(base_dir=None):
    existing = get_run_tempdir()
    if existing is not None:
        yield existing
        return
    path = get_run_tempdir(create=True, base_dir=base_dir)
    try:
        yield path
    finally:
        _cleanup_owned_tempdir(path)


def _check_file_identity(path, original, *, target=None):
    if not os.path.samestat(original, os.lstat(path)) or (
        target is not None and not os.path.samestat(target, os.stat(path))
    ):
        raise OSError(f"File replaced during atomic output: {path}")


def _set_staged_metadata(fd, staged, mode, *, times=None):
    def destination(operation):
        if operation in os.supports_fd:
            return fd
        # Some platforms only accept a path. Check it before each operation.
        _check_file_identity(staged, os.fstat(fd))
        return staged

    if times is not None:
        os.utime(destination(os.utime), ns=times)
    os.chmod(destination(os.chmod), mode)


@contextmanager
def atomic_output_file(destination, *, creation_mode=None):
    """Yield a staging descriptor and path, then publish on successful exit.

    This context owns the descriptor. Wrap it with closefd=False. Staging is
    private by default. An explicit creation mode is subject to the umask.
    """
    parent = os.path.dirname(destination) or "."
    if creation_mode is None:
        fd, staged = tempfile.mkstemp(prefix=".csubst-", suffix=".tmp", dir=parent)
    else:
        # mkstemp always requests 0600. Let the OS apply the umask at creation.
        staged = os.path.join(parent, f".csubst-{uuid.uuid4().hex}.tmp")
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(staged, flags, creation_mode)
    original = None
    try:
        try:
            original = os.fstat(fd)
            yield fd, staged
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            raise
        # Windows requires closing the file before replacing it.
        os.close(fd)
        _check_file_identity(staged, original)
        os.replace(staged, destination)
    except BaseException:
        if original is not None:
            with suppress(OSError):
                _check_file_identity(staged, original)
                os.remove(staged)
        raise


@contextmanager
def stage_report(publication, path, mode, **kwargs):
    """Close the writer now and let the caller's ExitStack publish on success."""
    try:
        permissions = os.lstat(path).st_mode & 0o777
    except FileNotFoundError:
        permissions = None
    creation_mode = 0o666 if permissions is None else None
    fd, staged = publication.enter_context(atomic_output_file(path, creation_mode=creation_mode))
    with os.fdopen(fd, mode, closefd=False, **kwargs) as handle:
        yield handle
    if permissions is not None:
        _set_staged_metadata(fd, staged, permissions)
    os.fsync(fd)


def stage_summary(publication, summary_tsv, summary_json, frame, payload):
    with stage_report(publication, summary_tsv, "w", encoding="utf-8", newline="") as handle:
        tsv.write_dataframe(frame, handle)
    with stage_report(publication, summary_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True, allow_nan=False)


def checked_summary_paths(g, command, write_manifest, protected=()):
    ensure_output_layout(g)
    paths = [output_path(g, f"{command}_summary.{ext}") for ext in ("tsv", "json")]
    if write_manifest:
        paths.append(output_path(g, "outputs.tsv"))
    output_safety.check_report_destinations(paths, g["log_file"], protected)
    return paths


def write_summary_pair(g, command, frame, payload, *, write_manifest):
    paths = checked_summary_paths(g, command, write_manifest)
    summary_tsv, summary_json = paths[:2]
    with ExitStack() as publication:
        stage_summary(publication, summary_tsv, summary_json, frame, payload)
        output_safety.check_report_destinations(paths, g["log_file"])
    print(f"Writing {command} summary TSV: {summary_tsv}", flush=True)
    print(f"Writing {command} summary JSON: {summary_json}", flush=True)
    return summary_tsv, summary_json


def replace_file_cross_device(source, destination):
    """Atomically materialize ``source`` at ``destination`` across filesystems."""
    source = os.path.abspath(str(source))
    destination = os.path.abspath(str(destination))
    if source == destination:
        return destination
    try:
        if os.path.samefile(source, destination):
            return destination
    except FileNotFoundError:
        pass
    parent = os.path.dirname(destination) or "."
    os.makedirs(parent, exist_ok=True)
    # Copy through symlinks, but remove only the original directory entry.
    entry = os.lstat(source)
    target = os.stat(source) if stat.S_ISLNK(entry.st_mode) else None
    info = target or entry
    if stat.S_ISFIFO(info.st_mode):
        raise shutil.SpecialFileError(f"`{source}` is a named pipe")
    with open(source, "rb") as src:
        if not os.path.samestat(info, os.fstat(src.fileno())):
            raise OSError(f"Source file replaced while opening: {source}")
        with atomic_output_file(destination) as (fd, staged):
            with os.fdopen(fd, "wb", closefd=False) as out:
                shutil.copyfileobj(src, out)
            _set_staged_metadata(
                fd, staged, stat.S_IMODE(info.st_mode), times=(info.st_atime_ns, info.st_mtime_ns)
            )
            os.fsync(fd)
            _check_file_identity(source, entry, target=target)
    _check_file_identity(source, entry, target=target)
    os.remove(source)
    return destination


def run_subprocess_tee(command, cwd=None):
    """Run a child process while forwarding combined output through Python stdout."""
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    try:
        if process.stdout is not None:
            for line in process.stdout:
                print(line, end="", flush=True)
        return int(process.wait())
    except BaseException:
        # Output failures and Ctrl-C must not leave IQ-TREE or model workers
        # running after the command that owns them has failed.
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
