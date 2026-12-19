"""Check that focal observations cannot enter the calibration and that holdouts omit the target."""
import numpy as np
import pandas as pd

from prediction import EFFECTS, divergence, fit_effects


def check_features():
    rng = np.random.default_rng(526)
    parent = rng.dirichlet(np.ones(6), (8, 32))
    pairs = np.array([[0, 1], [4, 4], [2, 3], [2, 7]])
    distance = np.array([.2, 0., .5, .8])
    edges = pd.DataFrame(dict(site_a=np.arange(1, 17), site_b=np.arange(17, 33), angstrom=6.))
    x, tv = divergence(parent, pairs, edges, distance)
    assert tv[1] == 0.
    for value in x.values():
        np.testing.assert_array_equal(value[1], 0.)
    observed = np.abs(parent[0] - parent[1]).sum(axis=1) * .5
    np.testing.assert_allclose(x['global_all'][0, 0], observed[1:].mean())
    np.testing.assert_allclose(x['global_block'][0, 0], observed[4:].mean())
    np.testing.assert_allclose(x['contact'][0, 0], observed[16])
    np.testing.assert_allclose(x['tree'][0], .2)
    parent[0, 0] = parent[1, 0]
    y, _ = divergence(parent, pairs, edges, distance)
    for name in x:
        np.testing.assert_allclose(y[name][:, 0], x[name][:, 0], atol=1.e-14)
    parent[0, 1:4] = parent[1, 1:4]
    y, _ = divergence(parent, pairs, edges, distance)
    np.testing.assert_allclose(y['global_block'][:, :4], x['global_block'][:, :4], atol=1.e-14)
    parent[0, 4:] = 0.
    y, _ = divergence(parent, pairs, edges, distance)
    np.testing.assert_array_equal(y['global_block'][0, :4], -1.)
    np.testing.assert_array_equal(y['contact'][0, :4], -1.)


def check_holdout():
    rng = np.random.default_rng(5227)
    e = rng.uniform(.02, 1., (48, 19))
    x = {key: rng.uniform(.01, .9, e.shape) for keys in EFFECTS.values() for key in keys}
    obs = 2. * e * np.exp(-1.5 * x['contact'])
    test = np.arange(len(e)) % 3 == 0
    pred, fit = fit_effects(obs, e, x, test)
    np.testing.assert_allclose(fit['contact'], [1.5], atol=1.e-6)
    np.testing.assert_allclose(fit['within_contact'], [1.5], atol=1.e-6)
    np.testing.assert_allclose(fit['global_contact'], [0., 1.5], atol=1.e-6)
    obs[test] = rng.exponential(500., obs[test].shape)
    new, beta = fit_effects(obs, e, x, test)
    for name in EFFECTS:
        np.testing.assert_array_equal(beta[name], fit[name])
        np.testing.assert_array_equal(pred[name], new[name])
        np.testing.assert_allclose(pred[name][~test].sum(), e[~test].sum())
    zero, beta = fit_effects(np.zeros_like(obs), e, x, test)
    for name in EFFECTS:
        np.testing.assert_array_equal(beta[name], 0.)
        np.testing.assert_allclose(zero[name], e.sum(axis=1))


if __name__ == '__main__':
    check_features()
    check_holdout()
    print('Feature exclusion, training invariants, held-out perturbations and null fallback passed.')
