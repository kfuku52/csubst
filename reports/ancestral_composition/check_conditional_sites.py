"""Checks for conditional N predictions, including the independent clade replay."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from conditional_sites import PREDICTIONS, SCORES, allocate, tables

INDEX = ['baseline', 'predictor', 'quartile']
BANDS = ['all', '1', '2', '3', '4']
FIELDS = ['observed_n', 'expected_n', 'log_contribution']


def read(root):
    location, score = [pd.read_table(root / file, dtype={'quartile': str},
                                     converters={'observed_n': float, 'expected_n': float})
                       for file in (PREDICTIONS, SCORES)]
    score = score.set_index(INDEX)
    if not score.index.is_unique:
        raise ValueError('Duplicate site score.')
    return location.set_index(INDEX).sort_index(), score


def audit(root, weights, summary, observed):
    locations, scores = read(root)
    models = [(label, key.removeprefix('site_')) for label in weights
              for key in ['none', *weights[label]] if key == 'none' or key.startswith('site_')]
    expected = {(label, method, q) for label, method in models for q in BANDS}
    if set(scores.index) != expected or set(locations.index) != expected:
        raise ValueError('Incomplete site prediction series.')
    for label, predictor in models:
        parts = []
        for band in BANDS:
            key = label, predictor, band
            tab = locations.loc[[key]]
            score = scores.loc[key]
            ref = summary[label, 'none', band]
            np.testing.assert_array_equal(tab.site, np.arange(1, len(observed) + 1))
            cells = tab[FIELDS].to_numpy()
            if not (cells[:, :2] >= 0.).all() or np.isinf(cells).any():
                raise ValueError('Invalid site allocation.')
            if band == 'all':
                np.testing.assert_allclose(cells[:, 0], observed, rtol=1.e-11)
            else:
                raw = locations.loc[[(label, 'none', band)]]
                np.testing.assert_array_equal(cells[:, 0], raw.observed_n)
            sums = cells.sum(axis=0)
            np.testing.assert_allclose(sums[:2], [score.observed_n, score.expected_n], rtol=1.e-11)
            if not np.allclose(sums[:2], [float(ref['OCNany2spe']), float(ref['ECNany2spe'])],
                               rtol=1.e-10, atol=1.e-13):
                raise ValueError('Inconsistent site allocation totals.')
            missing = np.isnan(cells[:, 2])
            if (score.pairs != int(ref['pairs']) or (cells[missing, 0] <= 0.).any()
                    or not missing.sum() <= score.impossible_cells <= missing.sum() * score.pairs):
                raise ValueError('Inconsistent site support.')
            if predictor == 'none':
                np.testing.assert_array_equal(cells[~missing, 2], 0.)
            gain = sums[2] / sums[0] if sums[0] else np.nan
            np.testing.assert_allclose(score.allocation_gain, gain, atol=1.e-14, rtol=1.e-10, equal_nan=True)
            parts.append(cells)
        np.testing.assert_allclose(parts[0], np.sum(parts[1:], axis=0), atol=1.e-13, rtol=1.e-10, equal_nan=True)
        rows = scores.loc[[(label, predictor, band) for band in BANDS]]
        assert rows.impossible_cells.iloc[0] == rows.impossible_cells.iloc[1:].sum()


def independent(dest, primary, test, y, fold, ranks, coefs, bands, names):
    """Direct row-wise allocation from raw profiles, without using the projection code."""
    locations, _ = read(dest)
    worst = 0.
    for row in coefs.itertuples():
        if not row.adjustment.startswith('site_'):
            continue
        label, predictor = row.baseline, row.adjustment[5:]
        b = primary[label][test]
        obs = y[test]
        scores = ranks @ np.array([getattr(row, name) for name in names])
        e = b.copy()
        ll = np.zeros_like(obs)
        for j, base in enumerate(b):
            if base.sum():
                change = np.exp(fold.active[j] * scores)
                ratio = change / np.average(change, weights=base)
                e[j] *= ratio
                ll[j] = obs[j] * np.log(ratio)
        ll[(b == 0.) & (obs > 0.)] = np.nan
        for band in BANDS:
            use = slice(None) if band == 'all' else bands == int(band)
            expected = np.column_stack([x[use].sum(axis=0) for x in (obs, e, ll)])
            actual = locations.loc[[(label, predictor, band)], FIELDS].to_numpy()
            np.testing.assert_allclose(actual, expected, atol=1.e-13, rtol=1.e-10, equal_nan=True)
            worst = max(worst, np.max(np.abs(actual[:, 1] - expected[:, 1])))
    return worst


def checks(invalid):
    b = np.array([[.1, .9, 0.], [0., 0., 0.], [3.e-208, 2.e-208, 1.e-208], [4., 0., 2.]])
    y = np.array([[.3, .7, 0.], [1., 0., .4], [0., 0., 0.], [1., 0., 2.]])
    active = np.ones_like(y, dtype=bool)
    active[0, 1] = False
    active[-1] = False
    z = np.log([2., .5, 1.])
    original = [x.copy() for x in (b, y, active, z)]
    e, ll = allocate(b, y, active, z)
    np.testing.assert_allclose(e[0], np.array([2., 9., 0.]) / 11.)
    np.testing.assert_allclose(ll[0], y[0] * np.log(np.array([2., 1., 1.]) / 1.1))
    np.testing.assert_array_equal(e[[1, 3]], b[[1, 3]])
    np.testing.assert_allclose(e[2], 6.e-208 * np.array([6., 1., 1.]) / 8., rtol=1.e-13)
    np.testing.assert_array_equal(np.isnan(ll), (y > 0.) & (b == 0.))
    np.testing.assert_array_equal(allocate(b, y * 4. + 2., active, z)[0], e)
    np.testing.assert_array_equal(allocate(b, y, active, z * 0.)[0], b)
    for a, old in zip([b, y, active, z], original, strict=True):
        np.testing.assert_array_equal(a, old)
    fold = SimpleNamespace(x=z[:, None], active=active)
    bands = np.array([1, 2, 2, 3])
    weights = {'site_VA': np.array([1.])}
    _, stat = tables('codon', b, y, fold, weights, bands)
    for _, group in stat.groupby('predictor'):
        np.testing.assert_array_equal(group.impossible_cells, [2, 0, 2, 0, 0])
        np.testing.assert_array_equal(group.allocation_gain.isna(), [True, False, True, False, True])
        assert group.allocation_gain.iloc[3] == 0.
    for data in [(b.ravel(), y.ravel(), active.ravel(), z), (-b, y, active, z), (b, -y, active, z),
                 (b, y, active.astype(int), z), (b, y, active, z + np.nan), (b, y, active, z[:-1])]:
        invalid(lambda: allocate(*data), 'Invalid N profiles')
    invalid(lambda: tables('codon', b, y, fold, weights, bands - 1), 'Invalid band')
    print('Verified site support, tiny and zero totals, empty bands and invariance to held-out counts.')
