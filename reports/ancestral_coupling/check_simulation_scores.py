"""Exact small checks for four-rate scoring and paired controls."""
import numpy as np

from simulation_scores import (ADJUSTMENTS, BASES, METHODS, collapse, paired_errors, paired_scores, scores)
from check_score import fixture
from panel_score import accuracy, frequencies, measures, paired_shifts


def example():
    raw = fixture()
    raw['N_internal'] = raw['N_moment'] * 2
    raw['codon_ecs'] = raw['ecs'] * 10
    for base in BASES:
        raw['scale/' + base] = 3.
        for method in ADJUSTMENTS:
            key = base + ':' + method
            raw['allocation/' + key] = 1. if method == 'contact' else 0.
            raw[key] = raw[base].copy()
            if method == 'intercept':
                raw[key] *= 3.
            if method == 'contact':
                raw[key][4:6] *= 2.
    return raw


def check():
    raw = example()
    table = collapse(raw, generating=False)
    np.testing.assert_array_equal(table, collapse(raw, generating=True))
    for base in BASES:
        col = METHODS.index(base)
        contact = METHODS.index(base + ':contact')
        np.testing.assert_array_equal(table[contact, :, 3], table[col, :, 3])
        np.testing.assert_allclose(table[contact, :, 2] / table[col, :, 2], [2., 1., 1., 1.])
        old, new = measures(table[[col, contact]])
        np.testing.assert_allclose(old[:2] - new[:2], np.log([1.25, 2.]))
    shape = (3, *table.shape)
    cube = np.broadcast_to(table, shape).copy()
    weights = frequencies(3, np.random.default_rng(784), 75)
    records = list(paired_errors(cube, weights))
    r, = [r for r in records if r['control'] == 'N_moment' and r['measure'] == 'contrast']
    np.testing.assert_allclose([r['delta_mae'], r['low'], r['high']], np.log(2.))
    np.testing.assert_allclose(measures(table)[METHODS.index('codon:contact'), 0], np.log(11.))
    gain, = [r for r in scores(raw) if r['baseline'] == 'N_moment' and r['model'] == 'contact']
    np.testing.assert_allclose(gain['count_gain'], 8 * np.log(2.) - 4)
    np.testing.assert_allclose(gain['normalized_gain'], 8 * np.log(2.) - 22 * np.log(1.25))
    # Missing site-allocation score in just one replicate must not remove count data.
    rows = list(scores(raw)) * 2
    raw['allocation/N_moment:contact'] = np.nan
    rows.extend(scores(raw))
    paired = [r for r in paired_scores(rows, weights) if r['baseline'] == 'N_moment' and r['control'] == 'global']
    a, = [r for r in paired if r['measure'] == 'allocation_gain']
    assert a['paired'] == 2
    np.testing.assert_allclose([a['gain'], a['low'], a['high']], 1. / 22)
    c, = [r for r in paired if r['measure'] == 'count_gain']
    assert c['paired'] == 3
    np.testing.assert_allclose(c['gain'], gain['count_gain'] / 22)
    # Validate reference indexing when the target is not the first method.
    selected = ['codon:contact', 'N_moment', 'target']
    results, pooled = accuracy(cube[:, [METHODS.index(k) for k in selected]], weights, methods=selected)
    row, = [r for r in results if r['method'] == 'target' and r['measure'] == 'level']
    assert row['mae'] == 0.
    shifts = paired_shifts(dict(signal=pooled, drift=pooled * 0.), methods=selected)
    row, = [r for r in shifts if r['method'] == 'target' and r['measure'] == 'level']
    np.testing.assert_allclose(row['recovery'], 1.)
    raw['obs_n'][~raw['test']] = 0.
    raw['N_moment:intercept'] *= 0.
    summary = collapse(raw, generating=False)
    assert np.isnan(measures(summary)[METHODS.index('intercept'), 0])
    assert np.isfinite(measures(summary)[METHODS.index('N_moment'), 0])


if __name__ == '__main__':
    check()
    print('Paired errors, scale, allocation, zeros and recovered shifts match the analytical cases.')
