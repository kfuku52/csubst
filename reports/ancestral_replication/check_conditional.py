"""Explicit stratified probabilities and direct holdout calculations on small examples."""
import numpy as np
import pandas as pd

from conditional import GAMMA, MAPS, conditioned, evaluate, geometry, groups
from signed import oriented
from transfer import adjusted


def scalar(obs, base, means, mask, membership):
    gain, info = np.zeros(2), 0.
    for i, use in enumerate(mask):
        for group in np.unique(membership[use]):
            take = use & (membership == group) & (base[i] > 0.)
            y, e = obs[i, take], base[i, take]
            if len(e) < 2:
                continue
            info += y.sum()
            for j, x in enumerate(means):
                tilted = e * np.exp(GAMMA * x[take])
                gain[j] += y @ np.log((tilted / tilted.sum()) / (e / e.sum()))
    return gain, info


def compare(seed):
    rng = np.random.default_rng(seed)
    n, length = 10, int(rng.integers(7, 70))
    xyz = rng.normal(size=(length, 3)) * 6.
    xyz[:3] = np.nan
    divergence = rng.random((n, length))
    valid = rng.random((n, length)) > .3
    train = rng.random(n) < .6
    train[0], train[1] = True, False
    available = valid[train].any(axis=0) & np.isfinite(xyz).all(axis=1)
    packing = geometry(xyz)
    bins = groups(divergence, valid, train, available, *packing)
    divergence[~train] = rng.random(divergence[~train].shape)
    new = groups(divergence, valid, train, available, *packing)
    assert tuple(bins) == MAPS
    for name in bins:
        np.testing.assert_array_equal(bins[name], new[name])
    e = rng.random((n, length))
    e[e < .15] = 0.
    y = e * rng.exponential(size=e.shape)
    means = rng.uniform(-1., 1., size=(2, length))
    mask = valid & available
    for membership in [*bins.values(), np.arange(length)]:
        g, m = conditioned(y, e, means, mask, membership)
        a, b = scalar(y, e, means, mask, membership)
        np.testing.assert_allclose(g, a, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(m, b, atol=1.e-12)
    x = np.zeros_like(e)
    x[0, 0] = 1.
    e[0, 0] = 0.
    assert np.isnan(conditioned(x, e, means, mask, bins['joint'])[0]).all()


def folds():
    rng = np.random.default_rng(714)
    clades = np.array([(a, b) for a in range(5) for b in range(a, 5)] * 3)
    n, length = len(clades), 30
    cb = pd.DataFrame(clades, columns=['fold_a', 'fold_b'])
    obs, e, tv = rng.random((3, n, length))
    valid = rng.random(tv.shape) > .1
    xyz = rng.normal(size=(length, 3)) * 6.
    cb['dist_bl'] = rng.random(n)
    cb['OCNany2spe'] = obs.sum(axis=1)
    cb['OCSany2spe'] = rng.random(n)
    cb['codon_ECS'] = rng.random(n)
    scored, _ = evaluate(cb, obs, {'codon': e}, tv, valid, xyz)
    scored = scored.set_index('model')
    z, _ = oriented(tv, valid, xyz, clades, np.zeros((2, *tv.shape)))
    for suffix in ['', '_swap']:
        field = z['background' + suffix]
        gain = adjusted(e, obs, field, GAMMA)[1].sum() / obs.sum()
        np.testing.assert_allclose(scored.loc['gene' + suffix, 'allocation_gain'], gain)
        np.testing.assert_allclose(scored.loc['fold' + suffix, 'allocation_gain'], gain)
        for model in ['gene', 'fold']:
            idx = np.zeros(n) if model == 'gene' else 5 * clades[:, 0] + clades[:, 1]
            expected = np.zeros(n)
            for j in np.unique(idx):
                subset = idx == j
                expected[subset] = adjusted(e[subset], obs[subset], field[subset], GAMMA)[0]
            bands = np.searchsorted(cb.dist_bl.quantile([.25, .5, .75]).to_numpy(), cb.dist_bl)
            for j in range(4):
                ok = bands == j
                value = (obs[ok].sum() / expected[ok].sum()) / (cb.OCSany2spe[ok].sum() / cb.codon_ECS[ok].sum())
                np.testing.assert_allclose(value, scored.loc[model + suffix, 'q' + str(j + 1)])


if __name__ == '__main__':
    for seed in range(48):
        compare(seed)
    folds()
    print('Conditional probabilities, support, partition independence and fold normalization verified.')
