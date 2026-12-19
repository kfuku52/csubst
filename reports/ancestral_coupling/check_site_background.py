"""Check fixed structural tilts against the earlier cross-validation implementation."""
from pathlib import Path
import sys

import numpy as np

from site_background import Background, GAMMA, LABELS, contrasts, tilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_sidechain'))
from signed import oriented
from transfer import adjusted


def check(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(12, 50)
    group = np.sort(rng.integers(0, 5, size=(n, 2)), axis=1)
    group[:3] = [(0, 1), (2, 3), (0, 1)]
    test = (group == [0, 1]).all(axis=1)
    train = ~np.isin(group, [0, 1]).any(axis=1)
    length = rng.integers(7, 45)
    x = rng.random((n, length))
    xyz = rng.normal(size=(length, 3)) * 6.
    xyz[rng.random(length) < .1] = np.nan
    eligible = rng.random(x.shape) > .15
    eligible[train, length // 2] = False
    ref, _ = oriented(x, eligible, xyz, group, np.zeros((2, *x.shape)))
    use = test | train
    fitted = Background.fit(x[use], eligible[use], xyz, test[use])
    assert np.all(fitted.means[:, length // 2] == 0.)
    assert np.array_equal(fitted.count > 0, contrasts(x[train], eligible[train], xyz).support.any(axis=0))
    # Change every focal divergence and every excluded row. Given the
    # same missingness pattern, both fitted weight vectors must be fixed.
    x[~train] = rng.random(x[~train].shape)
    perturbed = Background.fit(x[use], eligible[use], xyz, test[use])
    np.testing.assert_array_equal(perturbed.means, fitted.means)
    base, obs = rng.random((2, test.sum(), length))
    values, settings, by_site = fitted.apply('codon', base, obs)
    for i, key in enumerate(LABELS):
        field = ref[['background', 'background_swap'][i]][test]
        expected, gains = adjusted(base, obs, field, GAMMA)
        recalibrated = base * np.exp(GAMMA * field)
        recalibrated *= base.sum() / recalibrated.sum()
        np.testing.assert_allclose(values[key], expected, rtol=1.e-13)
        np.testing.assert_allclose(by_site[key], recalibrated.sum(axis=0), rtol=1.e-13)
        np.testing.assert_allclose(settings[i]['allocation_gain_global'], gains.sum() / obs.sum(), atol=1.e-13)
        count = (obs.sum(axis=1) * np.log(expected / base.sum(axis=1)) - expected + base.sum(axis=1)).sum()
        np.testing.assert_allclose(settings[i]['count_gain_global'], count / obs.sum(), atol=1.e-13)


def edge_cases():
    # One mirrored offset. Greater divergence at the closer site gives
    # a negative effect and, with gamma -4, a larger relative weight.
    xyz = np.zeros((7, 3))
    xyz[:, 0] = [2., 5., 6., 0., 8., 9., 22.]
    x = np.zeros((4, 7))
    x[0, 0] = 1.
    ok = np.ones_like(x, dtype=bool)
    ok[2, -1] = False
    model = Background.fit(x, ok, xyz, np.array([False, False, True, True]))
    a, b = np.exp(-.5 * (np.array([2., 22.]) / 8.)**2)
    np.testing.assert_allclose(model.means[0, 3], -.5 * (a - b) / (1. + a + b))
    updated, _ = tilt(np.ones((2, 7)), model.means[0], model.eligible)
    assert updated[1, 3] > updated[0, 3] == updated[0, 0]
    zeros = np.zeros((2, 7))
    values, settings, _ = model.apply('codon', zeros, zeros)
    for label, row in zip(LABELS, settings, strict=True):
        np.testing.assert_array_equal(values[label], [0., 0.])
        assert np.isnan(row['allocation_gain_global']) and np.isnan(row['count_gain_global'])
    absent = np.full_like(xyz, np.nan)
    no_structure = Background.fit(x, ok, absent, np.array([False, False, True, True]))
    base = np.arange(14, dtype=float).reshape(2, 7)
    values, settings, _ = no_structure.apply('codon', base, np.ones_like(base))
    for label, row in zip(LABELS, settings, strict=True):
        np.testing.assert_array_equal(values[label], base.sum(axis=1))
        assert np.isnan(row['allocation_gain_global']) and row['count_gain_global'] == 0.


if __name__ == '__main__':
    edge_cases()
    for seed in range(64):
        check(seed)
    print('Verified fixed site means, fold separation, support, orientation controls and independent scores.')
