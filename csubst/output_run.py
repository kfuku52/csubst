"""Preserve earlier search tables and record the state of the current run."""

import json
import os
import re
import stat
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from csubst import output_safety, resource_cache, runtime


_reserved_search_lock: ContextVar[str | None] = ContextVar('csubst_reserved_search_lock', default=None)


def _acquire_search_lock(lock):
    return resource_cache.acquire_exclusive_lock(
        lock, lock_label='search output', poll_seconds=.1, timeout_seconds=.1,
    )


@contextmanager
def search_output_lock(g):
    """Reserve a search namespace before the CLI opens its log."""
    layout = runtime.ensure_output_layout(dict(g), create_dir=True)
    lock = resource_cache.resolve_path_lock_path(runtime.output_path(layout, 'search_run.json'))
    with _acquire_search_lock(lock):
        token = _reserved_search_lock.set(lock)
        try:
            yield
        finally:
            _reserved_search_lock.reset(token)


@contextmanager
def _claim_search_lock(lock):
    if _reserved_search_lock.get() != lock:
        with _acquire_search_lock(lock):
            yield
        return
    # Consume the CLI reservation for this run only. A nested or concurrent
    # search must still acquire the physical lock and cannot borrow ownership.
    token = _reserved_search_lock.set(None)
    try:
        yield
    finally:
        _reserved_search_lock.reset(token)


def _search_tables(g):
    root = Path(g['outdir'])
    prefix = re.escape(g['output_prefix'])
    pattern = re.compile(prefix + r'_(?:cb_[0-9]+|cb_stats|cb_max_k|b|bs|s|cs|cbs)\.tsv$')
    return sorted(path for path in root.iterdir() if pattern.fullmatch(path.name))


def _remove_running_record(manifest, record):
    # Publication can succeed before the writer reports an interruption.
    try:
        info = manifest.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return
        current = json.loads(manifest.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return
    if current == record and os.path.samestat(info, manifest.lstat()):
        manifest.unlink()


def _rollback_search_setup(previous, archive, manifest, record):
    blocked = None
    if record is not None:
        try:
            _remove_running_record(manifest, record)
        except OSError as exc:
            blocked = exc

    # A rename can take effect even if os.replace raises. Check both locations
    # against the original files, including tables we might never have moved.
    for path, original in previous.items():
        if path == manifest and blocked is not None:
            break  # Never advertise an incomplete set of restored tables.
        saved = archive / path.name
        try:
            archived = os.path.lexists(saved)
            if archived:
                if not os.path.samestat(saved.lstat(), original):
                    raise OSError(f'Archived search output changed: {saved}')
                # Linking fails atomically on any occupant, even a dangling symlink.
                os.link(saved, path, follow_symlinks=False)
            if not os.path.samestat(path.lstat(), original):
                raise FileExistsError(f'Search output changed: {path}')
            if archived:
                saved.unlink()
        except OSError as exc:
            # Recover other tables, leaving blocked files and the record in history.
            blocked = blocked or exc
    if blocked is not None:
        raise blocked
    if previous:
        archive.rmdir()


@contextmanager
def search_run(g):
    layout = runtime.ensure_output_layout(dict(g), create_dir=True)
    root = Path(layout['outdir'])
    run_id = uuid.uuid4().hex
    manifest = runtime.output_path(layout, 'search_run.json')
    lock = resource_cache.resolve_path_lock_path(manifest)
    # Fail promptly instead of mixing tables from concurrent invocations.
    with _claim_search_lock(lock):
        paths = _search_tables(layout)
        if os.path.lexists(manifest):
            paths.append(Path(manifest))
        previous = {}
        for path in paths:
            output_safety.validate_destination(path)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Search output is not a regular file: {}'.format(path))
            previous[path] = info
        history = root / '.csubst_search_history'
        if history.is_symlink():
            raise ValueError('Search history must not be a symbolic link: {}'.format(history))
        archive = history / run_id
        if previous:
            archive.mkdir(parents=True, exist_ok=False)
        record = None
        try:
            # Withdraw the old completion record before any table disappears.
            for path in reversed(previous):
                os.replace(path, archive / path.name)
            if os.path.lexists(manifest):
                raise FileExistsError(f'Search run record already exists: {manifest}')
            record = {'schema_version': 1, 'run_id': run_id, 'status': 'running',
                      'archived_outputs': [str((archive / path.name).relative_to(root)) for path in previous],
                      'outputs': []}
            resource_cache.atomic_write_json(manifest, record)
        except BaseException as error:
            try:
                _rollback_search_setup(previous, archive, Path(manifest), record)
            except BaseException as rollback_error:
                raise error from rollback_error
            raise
        try:
            yield
        except BaseException as exc:
            record.update(status='failed', error=str(exc))
            raise
        else:
            record['status'] = 'complete'
        finally:
            record['outputs'] = [path.name for path in _search_tables(layout)]
            resource_cache.atomic_write_json(manifest, record)
