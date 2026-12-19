"""Check batched changes of packing against direct site and pair calculations."""
import numpy as np
import pandas as pd

from position_controls import (BASES, CONTROLS, PAIR, conditional, direct, layouts,
                               linear_predictors, pair_scores, strata, stream, weights_for)
from compose import Fold, percentile
from coupling import allocation_gain
from evaluate_positions import compare, frequencies
from predict_all_sites import moved
from scores import score


def check_layouts(x, eligible):
    order, shifts = stream('replication', 'example', len(x), 11)
    p, audit = layouts(x, eligible, order, shifts)
    np.testing.assert_array_equal(p[:, 0], x[:, 2])
    np.testing.assert_array_equal(p[~eligible], 0.)
    subset = np.flatnonzero(eligible)
    for j, label in enumerate(CONTROLS):
        for k in range(len(shifts)):
            a = x[subset, 2]
            b = p[subset, 1 + j * len(shifts) + k]
            np.testing.assert_array_equal(np.sort(a), np.sort(b))
            if label == 'rotation' and len(a) > 1:
                assert any(np.array_equal(np.roll(a, i), b) for i in range(1, len(a)))
            if label == 'matched':
                group = strata(x[subset])
                for key in np.unique(group):
                    np.testing.assert_array_equal(np.sort(a[group == key]), np.sort(b[group == key]))
            np.testing.assert_allclose(audit[j, k], [(a != b).sum(), np.abs(a - b).sum()])
    return p


def check_estimates(rng, n, label, weights, x, p):
    b = rng.uniform(size=(n, len(x)))
    b[0] = 0.
    b[2, :5] = 0.
    y = rng.uniform(size=b.shape) * (b > 0.)
    active = rng.uniform(size=b.shape) > .15
    active[-2] = False
    a = direct(b, active, linear_predictors(x, p, weights, 'pair'))
    z = linear_predictors(x, p, weights, 'site')
    gain = conditional(b, y, active, z)
    syn = rng.random(n)
    obs = rng.random(n)
    raw = b.sum(axis=1) * rng.uniform(.8, 1.2, n)
    band = np.arange(n) % 4
    data = pd.DataFrame(dict(OCNany2spe=y.sum(axis=1), OCSany2spe=obs, codon_ECS=syn,
                             ECSany2spe=syn, **{label: raw, label + ':p:allocation': 0.}))
    summary = pair_scores(y.sum(axis=1), obs, a, raw, syn, band)
    for j in range(a.shape[1]):
        changed = x.copy()
        changed[:, 2] = p[:, max(0, j - 1)]
        f = Fold(np.arange(n), changed, active)
        pair, site = [key + ('_VAP' if j else '_VA') for key in ['pair', 'site']]
        rows = {k: (v, matrix) for k, v, matrix in moved(b, f, {k: weights[k] for k in [site, pair]})}
        np.testing.assert_allclose(a[:, j], rows[pair][0], rtol=1.e-12, atol=1.e-14)
        np.testing.assert_allclose(gain[j], allocation_gain(y, b, rows[site][1]).sum(), atol=1.e-12)
        data[label + ':p'] = rows[pair][0]
        single = score(data, band, label, 'p')
        single['profile_rms'] = np.log([single[f'q{k}'] for k in range(1, 5)]).std()
        np.testing.assert_allclose(summary[j], [single[k] for k in PAIR], atol=1.e-12)
    y[0, 0] = 1.
    assert np.isnan(conditional(b, y, active, z)).all()
    assert np.isnan(pair_scores(y.sum(axis=1), obs, a, raw, syn, band)[:, 2:]).all()


def check():
    rng = np.random.default_rng(3917)
    weights = weights_for('ALDOA', 'enzymes')
    np.testing.assert_array_equal(strata(np.array([[-.5, 0.], [0., 0.], [.499, .25], [-.1, -.25]])),
                                  [2, 22, 39, 17])
    for size in [0, 1, 9, 87]:
        x = rng.uniform(-.5, .5, (121, 4))
        x[::3, :2] = 0.
        eligible = rng.permutation(np.arange(len(x)) < size)
        x[:, 2] = percentile(rng.random(len(x)), eligible)
        p = check_layouts(x, eligible)
        for label in BASES:
            check_estimates(rng, 37, label, weights[label], x, p)
    differences = rng.normal(size=(8, 31))
    differences[2, 5] = np.nan
    differences[6] = np.nan
    stats = compare(np.zeros(8), -differences, frequencies(8, np.random.default_rng(478), 500))
    assert stats['valid'] == 6 and stats['undefined'] == 2
    complete = differences[[0, 1, 3, 4, 5, 7]]
    np.testing.assert_allclose(stats['gain'], complete.mean())
    np.testing.assert_allclose([stats['layout_low'], stats['layout_high']],
                               np.quantile(complete.mean(axis=0), [.025, .975]))
    sample = np.random.default_rng(478).integers(8, size=(500, 8))
    averages = differences.mean(axis=1)[sample]
    np.testing.assert_allclose([stats['low'], stats['high']],
                               np.quantile(np.nanmean(averages, axis=1), [.025, .975]))
    print('Verified 280 batch columns against separate calculations, including empty and singleton mappings.')


if __name__ == '__main__':
    check()
