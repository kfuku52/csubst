"""Exercise reducer scratch reopening in real worker processes."""

import os

import numpy as np
import pandas as pd
import pytest

from csubst import substitution
from sparse_fixtures import toy_reducer_tensor


def _write_and_report_pid(func, *args):
    func(*args)
    return os.getpid()


@pytest.mark.process
@pytest.mark.parametrize("task, reducer, attr", [
    ("cb", substitution.get_cb, "OCN"),
    ("cbs", substitution.get_cbs, "N"),
])
def test_parallel_reducer_matches_serial(tmp_path, monkeypatch, task, reducer, attr):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    monkeypatch.setitem(substitution.parallel._ADAPTIVE_JOB_POLICIES, task, (0, 1))
    ids = np.array([[2, 0], [1, 2], [0, 1]], dtype=np.int64)
    tensor = toy_reducer_tensor()
    expected = reducer(ids, tensor, attr=attr, g={"threads": 1, "float_type": np.float64})

    pids = []
    starmap = substitution.parallel.run_starmap

    def record_workers(func, args_iterable, n_jobs, backend):
        assert (n_jobs, backend) == (2, "multiprocessing")
        tasks = [(func, *args) for args in args_iterable]
        pids.extend(starmap(_write_and_report_pid, tasks, n_jobs, backend))

    monkeypatch.setattr(substitution.parallel, "run_starmap", record_workers)
    observed = reducer(ids, tensor, attr=attr, g={"threads": 2, "float_type": np.float64})
    assert pids and os.getpid() not in pids
    assert not list(tmp_path.iterdir())
    pd.testing.assert_frame_equal(observed, expected, check_exact=True)
