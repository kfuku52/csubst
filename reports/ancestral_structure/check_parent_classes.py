"""Verify reduced-alphabet distances, fixed-slope likelihoods and held-out isolation."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from parent_classes import DAYHOFF, MODELS, ORDER, SINGLE, SWAPS, aggregate, fitted, predict, predictors
from calibration import parent_distance


def alphabet(rng):
    parent = rng.random((5, 11, 20))
    parent[0, 0] = 0.
    grouped = aggregate(parent)
    expected = np.stack([sum(parent[..., ORDER.index(aa)] for aa in term) for term in DAYHOFF], axis=2)
    np.testing.assert_allclose(grouped, expected, atol=1.e-15)
    indices = rng.permutation(len(ORDER))
    for random in [False, True]:
        other = aggregate(parent[:, :, indices], [ORDER[k] for k in indices], random=random)
        np.testing.assert_allclose(other, aggregate(parent, random=random), atol=1.e-15)
        sizes = aggregate(np.eye(20)[None, ...], random=random).sum(axis=(0, 1))
        np.testing.assert_array_equal(sizes, list(map(len, DAYHOFF)))
    point = np.eye(20)[[ORDER.index(aa) for aa in 'AGD']][:, None, :]
    pairs = np.array([[0, 1], [0, 2]])
    np.testing.assert_array_equal(parent_distance(point, pairs)[0].ravel(), [1., 1.])
    np.testing.assert_array_equal(parent_distance(aggregate(point), pairs)[0].ravel(), [0., 1.])
    full, valid = parent_distance(parent, pairs)
    small, ok = parent_distance(grouped, pairs)
    assert not ok[0, 0] and (small <= full + 1.e-14).all()
    np.testing.assert_array_equal(valid, ok)
    for x, order in [(parent[..., :19], ORDER), (parent, ORDER[:-1] + ORDER[:1]), (-parent, ORDER),
                     (parent * np.nan, ORDER)]:
        try:
            aggregate(x, order)
        except ValueError:
            continue
        raise AssertionError('Malformed amino-acid input accepted.')


def example(rng, zero=False):
    pairs = np.array([*combinations(range(8), 2), *combinations(range(8, 12), 2)])
    train = pairs[:, 0] < 8
    parent = rng.exponential(size=(12, 16, len(ORDER)))
    parent[2, ::4] = 0.
    parent[9, 7] = 0.
    edges = [(i, j, rng.uniform(3., 8.)) for i, j in combinations(range(1, 16), 2) if j-i > 2 and rng.random() < .35]
    edges = pd.DataFrame(edges, columns=['site_a', 'site_b', 'angstrom'])
    maps = predictors(parent, pairs, edges)
    b = rng.random(maps['global'].shape)
    b[train, 1], b[4, :], b[~train, 4] = 0., 0., 0.
    x = maps['six_contact']
    y = np.zeros_like(b) if zero else b * np.exp(-3.*np.maximum(0., x)) * rng.uniform(.7, 1.3, b.shape)
    data = {k: v[train] for k, v in maps.items()}
    keep = data['global'] >= 0.
    exposure = np.where(keep, b[train], 0.)
    obs = np.where(keep & (exposure.sum(axis=0) > 0.), y[train], 0.)
    size = obs.sum(axis=0)
    models, gaps = {}, []
    for name, keys, fit, total, local in fitted(y[train], b[train], data):
        models[name] = fit
        adjusted = b[train] * fit.factors([data[k] for k in keys])
        np.testing.assert_allclose(adjusted.sum(axis=0), b[train].sum(axis=0), rtol=1.e-12, atol=1.e-14)
        if name in SWAPS:
            a, t = SWAPS[name]
            np.testing.assert_equal(total, models[a].beta[0])
            assert 0. <= local <= total

            def loss(step):
                log_factor = -((total - step) * data[a] + step * data[t])
                mass = (exposure * np.exp(log_factor)).sum(axis=0)
                positive = mass > 0.
                return size[positive] @ np.log(mass[positive]) - (obs * log_factor).sum()

            candidates = [0., total]
            if total > 0.:
                candidates.append(minimize_scalar(loss, bounds=(0., total), method='bounded').x)
            gaps.append(loss(local) - min(map(loss, candidates)))
        else:
            assert name in SINGLE
    assert max(gaps) <= 1.e-10
    trial = list(predict(y, b, maps, train, ~train))
    y[~train] = 100.*rng.random(y[~train].shape)
    other = list(predict(y, b, maps, train, ~train))
    assert [name for name, *_ in trial] == MODELS[1:]
    unsupported = (maps['global'][~train] < 0.) | (exposure.sum(axis=0) == 0.)
    for (name, pred, total, local), (k, comparison, s, t) in zip(trial, other, strict=True):
        assert (name, total, local) == (k, s, t)
        np.testing.assert_array_equal(pred, comparison)
        np.testing.assert_array_equal(pred[unsupported], b[~train][unsupported])
        if zero:
            np.testing.assert_array_equal(pred, b[~train])
    return max(gaps), [t for name, _, _, t in trial if name in SWAPS]


if __name__ == '__main__':
    rng = np.random.default_rng(91011)
    alphabet(rng)
    results = [example(rng, zero=(i == 0)) for i in range(24)]
    steps = np.array([r[1] for r in results])
    assert (steps == 0.).any() and (steps > 0.).any()
    print(steps.size, 'replacement fits, maximum objective gap', max(x[0] for x in results))
    print('Class aggregation, contraction, support, site normalization and response isolation verified.')
