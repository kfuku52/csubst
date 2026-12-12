"""Check actual threaded CSR reductions against serial and independent products."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from csubst import substitution


@pytest.mark.native
@pytest.mark.requires_cython
@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_threaded_projections_preserve_order_and_site_counts(tmp_path, monkeypatch, index_dtype):
    if substitution.substitution_sparse_cy is None:
        pytest.skip('Compiled sparse substitution extension is unavailable')
    rng = np.random.default_rng(1351)
    sites = 277
    dense = rng.random((8, 60 * sites))
    dense[0] = 0
    dense[1, 1::2] = 0
    dense[2, 500:] = 0
    dense[3, :] = 0
    dense[3, [16, 17, 34, 50, 99, 8000, -1]] = .75
    matrix = csr_matrix(dense)
    matrix.indices = matrix.indices.astype(index_dtype)
    matrix.indptr = matrix.indptr.astype(index_dtype)
    path = tmp_path / 'probabilities.npy'
    np.save(path, matrix.data)
    matrix.data = np.load(path, mmap_mode='r')
    matrix.indptr.flags.writeable = matrix.indices.flags.writeable = False
    ids = np.array([rng.choice(8, 4, replace=False) for _ in range(71)])
    ids[:3] = [[4, 5, 6, 7], [2, 3, 4, 5], [5, 0, 1, 7]]
    ids[-1] = ids[0]
    ids.flags.writeable = False

    calls = []
    run = substitution.parallel.run_starmap

    def record(*args, **kwargs):
        calls.append((kwargs['n_jobs'], kwargs['backend']))
        return run(*args, **kwargs)

    monkeypatch.setattr(substitution.parallel, 'run_starmap', record)
    reduce = substitution._calc_sparse_projection_products
    expected = np.array([dense[row].prod(axis=0).reshape(-1, sites).sum(axis=0) for row in ids])
    for num_site, reference in ((None, expected.sum(axis=1)), (sites, expected)):
        serial = reduce(matrix, ids, num_site=num_site)
        observed = reduce(matrix, ids, num_site=num_site, threads=3)
        np.testing.assert_array_equal(observed, serial)
        np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(reduce(matrix, ids[:2], threads=3), reduce(matrix, ids[:2]))
    assert calls == [(3, 'threading'), (3, 'threading')]
