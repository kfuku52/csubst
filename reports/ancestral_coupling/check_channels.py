"""Check decomposition, directional counts and paired missingness with known log effects."""
import numpy as np

from channels import decompose, diagnostics, frequencies, reductions


def check():
    counts = np.ones((4, 2, 4, 4))
    # Only the N channel changes between methods. Pair 0 has better omega
    # despite larger N error, while in pair 1 both improve.
    n = np.array([[.1, .8], [.9, .3], [-.4, -.4], [.5, .5]])
    s = np.array([.9, .1, .2, .1])[:, None]
    target = np.array([.6, .7, .2, .2])[:, None]
    counts[:, :, 0, 0] = np.exp(n[:, :1] + target)
    counts[:, :, 0, 2] = np.exp(n[:, :1] - n)
    counts[:, :, 3, 3] = np.exp(s)
    counts[-1, 1, 0, 2] = 0.
    y = decompose(counts, target)
    np.testing.assert_allclose(y[:-1, :, 0], n[:-1])
    np.testing.assert_allclose(y[:-1, :, 2], (n - s)[:-1])
    assert np.isnan(y[-1, 1]).all()
    d = diagnostics(y[:, 1])
    assert d['undefined'] == 1 and d['valid'] == 3
    np.testing.assert_allclose(d['twice_product'], 2 * (.8 * .9 + .3 * .1 - .4 * .2) / 3)
    weights = frequencies(4, np.random.default_rng(678), 500)
    gains = reductions(y[:, 1], y[:, 0], weights)
    assert gains['paired'] == 3 and gains['omega_ties'] == gains['n_ties'] == 1
    assert gains['both_better'] == gains['omega_better_n_worse'] == 1
    np.testing.assert_allclose([gains['omega_reduction'], gains['n_reduction']], [1.3 / 3, -.1 / 3])
    zeros = decompose(np.zeros_like(counts), target)
    assert np.isnan(zeros).all()
    assert np.isnan(reductions(zeros[:, 1], zeros[:, 0], weights)['n_reduction'])
    print('The N/S decomposition reproduces the exact log contrast and jointly tracks missing bins.')


if __name__ == '__main__':
    check()
