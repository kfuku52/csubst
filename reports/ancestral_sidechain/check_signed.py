"""Verify held-out centering, signed selection and the distribution across all toy orientations."""
from itertools import product

import numpy as np
import pandas as pd

from signed import BASES, center, folds, oriented, residuals, signed_curves
from smooth import contrasts
from evaluate_signed import evaluate, frequencies


def centering():
    group = np.array([[0, 0], [0, 1], [0, 1], [1, 2], [0, 2], [1, 1], [2, 2]])
    index, train = folds(group)
    z, r = rng.normal(size=(2, len(group), 2))
    for valid in [rng.random(len(group)) > .25, np.zeros(len(group), dtype=bool), group[:, 0] == 0]:
        observed, dual, mean, mean_dual = center(z, r, valid, index, train)
        direct = np.zeros((len(group), len(group)))
        background_map = np.zeros_like(direct)
        for i, job in enumerate(group):
            background = valid & ~np.isin(group, job).any(axis=1)
            if valid[i] and background.any():
                direct[i, i] = 1.
                direct[i, background] = -1. / background.sum()
                background_map[i, background] = 1. / background.sum()
        np.testing.assert_allclose(observed, direct @ z, atol=1.e-14)
        np.testing.assert_allclose(dual, direct.T @ r, atol=1.e-14)
        np.testing.assert_allclose(mean, background_map @ z, atol=1.e-14)
        np.testing.assert_allclose(mean_dual, background_map.T @ r, atol=1.e-14)
        np.testing.assert_allclose(observed + mean, z * np.diag(direct)[:, None], atol=1.e-14)
        constant = center(np.ones_like(z), r, valid, index, train)
        np.testing.assert_allclose(constant[0], 0., atol=1.e-15)


def directions():
    shape = 28, 9
    xyz = rng.normal(0., 7., size=(shape[1], 3))
    tv, valid = rng.random(shape), rng.random(shape) > .1
    folds = np.sort(rng.integers(4, size=(shape[0], 2)), axis=1)
    base = {name: rng.uniform(.02, .8, size=shape) for name in BASES}
    y = rng.uniform(.1, 1., size=shape)
    scores = residuals(base, y)
    saved = []
    effect, diag = oriented(tv, valid, xyz, folds, scores, retained=saved)
    uncentered, _ = contrasts(tv, valid, xyz)
    for key, check in [('raw', 'gauss_8'), ('swap', 'swap_8')]:
        np.testing.assert_allclose(effect[key], uncentered[check], atol=1.e-14)
    # A nine-site alignment gives exactly four independently swappable offsets.
    contributions = np.vstack(saved)
    assert contributions.shape == (4, 6)
    distribution = np.array(list(product([-1., 1.], repeat=4))) @ contributions
    np.testing.assert_allclose(distribution.mean(axis=0), 0., atol=1.e-14)
    np.testing.assert_allclose(distribution.std(axis=0), [v['orientation_sd'] for v in diag], atol=1.e-14)
    np.testing.assert_allclose(distribution[-1], [v['slope'] for v in diag], atol=1.e-14)
    for idx, row in enumerate(diag):
        z, b = effect[row['term']], base[row['baseline']]

        def gain(gamma):
            tilt = (b * np.exp(z * gamma)).sum(axis=1)
            return (gamma * (y * z).sum() - y.sum(axis=1) @ np.log(tilt / b.sum(axis=1))) / y.sum()

        eps = 1.e-5
        np.testing.assert_allclose(row['slope'], (gain(eps) - gain(-eps)) / (2. * eps), atol=1.e-10)


def transfer():
    shape = 42, 29
    xyz = rng.normal(0., 5., size=(shape[1], 3))
    tv, valid = rng.random(shape), rng.random(shape) > .05
    group = np.sort(rng.integers(5, size=(shape[0], 2)), axis=1)
    b = rng.uniform(.1, 1., size=shape)
    predictors = {name: b for name in BASES}
    effect, _ = oriented(tv, valid, xyz, group, residuals(predictors, b))
    for gamma in [-.5, .25]:
        y = b * np.exp(gamma * effect['centered']) * rng.uniform(.2, 2., size=(shape[0], 1))
        cb = pd.DataFrame(dict(OCNany2spe=y.sum(axis=1), OCSany2spe=3., ECSany2spe=2., codon_ECS=2.,
                               terminal=np.arange(shape[0]) % 2 == 0, dist_bl=rng.random(shape[0])))
        one = pd.DataFrame(signed_curves(cb, y, predictors, effect))
        genes = ['a', 'b', 'c']
        data = pd.concat([one.assign(dataset=name) for name in genes], ignore_index=True)
        draws = frequencies(len(genes), rng, 200)
        result = evaluate(data, genes, draws)
        table = result['selected']
        assert (table[table.method == 'centered'].gamma == gamma).all()
        assert (table[table.method == 'positive'].gamma >= 0.).all()
        stats = result['contrasts']
        sample = stats[(stats.candidate == 'centered') & (stats.metric == 'allocation_gain')]
        assert len(sample) == 12 and (sample['mean'] > 0.).all()


if __name__ == '__main__':
    rng = np.random.default_rng(16183)
    centering()
    directions()
    transfer()
    print('Centering, transpose, all 16 orientations, finite differences and both planted signs passed.')
