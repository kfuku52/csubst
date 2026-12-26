"""Shared destination checks and finalization for one CLI invocation."""

import os
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, TypedDict
from urllib.parse import quote


class _OutputState(TypedDict):
    protected: tuple[tuple[str, str], ...]
    finalizers: dict[str, Callable[[], None]]


_active: ContextVar[_OutputState | None] = ContextVar('csubst_output_safety', default=None)


def iqtree_manifest_input(state_path):
    # Multiple states can be protected together. A fit's mutable label must
    # not exempt an alias of a different state's manifest.
    state_path = os.path.abspath(state_path)
    return f'input IQ-TREE provenance manifest for {state_path}', state_path + '.csubst-manifest.json'


def same_path(left, right):
    if os.path.realpath(left) == os.path.realpath(right):
        return True
    try:
        return os.path.samefile(left, right)
    except (FileNotFoundError, NotADirectoryError):
        return False


def check_destination(path, protected, *, mutable_input_label=None):
    for label, source in protected:
        if label == mutable_input_label:
            continue
        if same_path(path, source):
            raise ValueError('Output must not overwrite {}: {}'.format(label, source))


def validate_destination(path, *, mutable_input_label=None):
    state = _active.get()
    if state is not None and isinstance(path, (str, os.PathLike)):
        check_destination(path, state['protected'], mutable_input_label=mutable_input_label)


def check_report_destinations(paths, log_path, protected=()):
    """Check all aliases before reporting a nonregular destination."""
    paths = [Path(path) for path in paths]
    protected = dict.fromkeys([*protected, ('log --log_file', log_path)])
    for path in paths:
        try:
            validate_destination(path)
            check_destination(path, protected)
        except OSError:
            # samefile cannot follow a symlink loop. Reject it via lstat below.
            if not os.path.islink(path):
                raise

    log_parents = Path(os.path.realpath(log_path)).parents
    for path in paths:
        if (path.parent.resolve() / path.name) in log_parents:
            raise ValueError(f'--log_file must not be inside a report destination: {path}')
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f'Report destination is not a regular file: {path}')


def register_finalizer(path, callback):
    state = _active.get()
    if state is not None:
        state['finalizers'][os.path.abspath(path)] = callback


@contextmanager
def output_context(protected):
    state: _OutputState = {'protected': tuple(protected), 'finalizers': {}}
    token = _active.set(state)
    try:
        yield
    finally:
        try:
            for finalize in tuple(state['finalizers'].values()):
                finalize()
        finally:
            _active.reset(token)


def trait_filename(trait):
    """Encode labels injectively while retaining historical simple filenames."""
    return quote(str(trait), safe='._-')
