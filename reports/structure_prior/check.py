"""Small independent checks for the research scripts. Run from the repository root."""
import numpy as np
from scipy.linalg import expm

from csubst import empirical_urn as urn
from panel import background, shared_kernel, sim
from prior import coincidence_factor, packing_feature, shrink


def check_shrinkage():
    rng = np.random.default_rng(8989)
    x = packing_feature(np.r_[np.arange(80), np.nan])
    assert x[-1] == 0
    # Intentionally nonuniform masks and sites with no training support.
    ok = rng.random((35, len(x))) > .12
    ok[:, 35] = False
    counts = rng.poisson(.5 * np.exp(.7 * x), size=ok.shape).astype(float) * ok
    base, w0 = urn.fit_site_rates(counts, ok)
    flat, w, beta = shrink(counts, ok, np.zeros_like(x))
    np.testing.assert_array_equal(base, flat)
    assert w == w0 and beta == 0.
    rate, w, beta = shrink(counts, ok, x)
    assert np.isfinite(rate).all() and np.all(rate > 0) and .5 < beta < .9
    assert 0 < w <= 1
    np.testing.assert_allclose(rate.mean(), 1.)
    assert shrink(counts, ok, -x)[2] == 0.
    np.testing.assert_array_equal(shrink(np.zeros_like(counts), ok, x)[0], np.ones_like(x))


def check_pair_moment():
    # Independent Beta(a, b) formula for either of two categories.
    p = np.array([.2, .8])
    a = np.array([2., 8.])
    factor = coincidence_factor(p, weight=.4, mass=6.)
    np.testing.assert_allclose(p**2 * factor, a * (a + 1) / 110.)
    np.testing.assert_array_equal(coincidence_factor(p, weight=1., mass=6.), [1., 1.])


def check_truth():
    # The first and second rows agree on quantiles [0,.25) and [.5,1).
    n = np.array([[.1, .3], [.3, .3]])
    np.testing.assert_allclose(shared_kernel(n), [[.16, .4 * .6 * .75], [.4 * .6 * .75, .36]])
    q = np.full((4, 4), .25) - np.eye(4)
    aa = np.array([0, 0, 1, 2])
    for x in [.1, 1., 2.5]:
        adjusted = background(q, aa, x)
        assert adjusted[0, 1] == .25 and adjusted[0, 2] == .25 * x
        p = expm(.08 * adjusted)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(p.sum(axis=0), 1.)
        f, s = sim.feature_kernel(p, aa)
        # Direct enumeration of the two endpoint events.
        for i in range(4):
            for j in range(4):
                a = b = 0.
                for u in range(4):
                    for v in range(4):
                        if aa[i] != aa[u] and aa[j] != aa[v] and aa[u] == aa[v]:
                            a += p[i, u] * p[j, v]
                        if i != u and j != v and u == v and aa[i] == aa[u] and aa[j] == aa[v]:
                            b += p[i, u] * p[j, v]
                np.testing.assert_allclose([f[i] @ f[j], s[i] @ s[j]], [a, b])


if __name__ == '__main__':
    check_shrinkage()
    check_pair_moment()
    check_truth()
    print('Shrinkage, pair moment and generating kernel checks passed.')
