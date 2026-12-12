import itertools

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from csubst import substitution
from csubst.synonymous_bound import FoldedOCS


@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_bound_preserves_exact_passes_and_input_order(index_dtype):
    rng = np.random.default_rng(1429)
    dense = rng.uniform(0, 0.08, size=(12, 1907))
    dense[rng.random(dense.shape) < 0.78] = 0
    projection = csr_matrix(dense)
    projection.indices = projection.indices.astype(index_dtype)
    projection.indptr = projection.indptr.astype(index_dtype)
    for array in (projection.data, projection.indices, projection.indptr):
        array.flags.writeable = False
    screen = FoldedOCS(projection, bins=1024)
    for k in (4, 5, 6, 7, 10):
        ids = np.array(list(itertools.combinations(range(12), k)))[::-1]
        exact = substitution._calc_sparse_projection_products(projection, ids)
        keep = screen.could_pass(ids, minimum=1e-9)
        assert keep[exact >= 1e-9].all()
        np.testing.assert_array_equal(
            substitution._calc_sparse_projection_products(projection, ids[keep]), exact[keep],
        )
        np.testing.assert_array_equal(screen.could_pass(ids[::-1], 1e-9), keep[::-1])
    assert not keep.all()


def test_collision_is_only_a_false_positive_and_equality_is_retained():
    projection = csr_matrix([[1., 0., 0.], [0., 0., 1.], [1e-9, 0., 0.], [0., 0., 0.]])
    screen = FoldedOCS(projection, bins=2)
    ids = np.array([[0, 1], [0, 2], [2, 3], [0, 1]])
    np.testing.assert_array_equal(screen.could_pass(ids, 1e-9), [True, True, False, True])
    np.testing.assert_array_equal(substitution._calc_sparse_projection_products(projection, ids),
                                  [0., 1e-9, 0., 0.])
    assert screen.could_pass(ids, 0.).all()
    assert screen.could_pass(ids, 1e-310).all()
    assert screen.could_pass(ids[:0], 1e-9).shape == (0,)


@pytest.mark.parametrize('invalid', [np.nan, -1e-20, np.inf, 1.1])
def test_checks_only_rows_in_use(invalid):
    screen = FoldedOCS(csr_matrix([[1.], [0.], [invalid]]))
    assert not screen.could_pass([[0, 1]], 1e-9).any()
    with pytest.raises(ValueError, match='row 2'):
        screen.could_pass([[0, 2]], 1e-9)


def test_reject_invalid_inputs():
    projection = csr_matrix([[0.5], [0.5]])
    with pytest.raises(ValueError, match='CSR'):
        FoldedOCS(projection.tocsc())
    with pytest.raises(ValueError, match='power of two'):
        FoldedOCS(projection, bins=3)
    screen = FoldedOCS(projection)
    for bad in (-1, 2):
        with pytest.raises(IndexError):
            screen.could_pass([[0, bad]], 1e-9)
    with pytest.raises(ValueError, match='branch IDs'):
        screen.could_pass([[0, 1.5]], 1e-9)
    with pytest.raises(ValueError, match='cutoff'):
        screen.could_pass([[0, 1]], np.nan)
