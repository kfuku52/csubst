"""Numerical contracts for seed-level uncertainty and preservation of biological signals."""
import numpy as np

from panel_score import (BETA, INDEX, accuracy, frequencies, log_omega, measures, paired_shifts,
                         summarize_one, weighted_mean)


def fixture():
    test = np.arange(12) >= 4
    distance = np.array([.1, .2, .3, .4, .1, .1, .2, .2, .3, .3, .4, .4])
    n = np.array([8., 4., 4., 8., 4., 4., 3., 3., 2., 2., 2., 2.])
    neutral = np.full(len(n), 2.)
    data = {name: neutral for name in ['obs_s', 'ecs', 'codon_ecs', 'empirical_all',
                                       'codon', 'N_moment', 'N', *BETA]}
    data.update(test=test, obs_n=n, distance=distance,
                truth=np.column_stack([distance[test], neutral[test], neutral[test], n[test]]),
                actual=np.column_stack([n[test], neutral[test]]))
    return data


def checks():
    data = fixture()
    counts, sizes, factor = summarize_one(data)
    np.testing.assert_array_equal(sizes, 2)
    np.testing.assert_allclose(factor, 3.)
    stats = measures(counts)
    np.testing.assert_allclose(np.exp(stats[0]), [1.375, 2., 2., 1.5, 1., 1.])
    np.testing.assert_allclose(stats[INDEX['global']], stats[0])
    np.testing.assert_allclose(stats[INDEX['intercept'], 0], stats[0, 0] - np.log(3.))
    np.testing.assert_allclose(stats[INDEX['intercept'], 1], stats[0, 1])
    weights = frequencies(4, np.random.default_rng(892), 200)
    np.testing.assert_array_equal(weights.sum(axis=1), 4.)
    np.testing.assert_array_equal(weights[0], 1.)
    assert np.isnan(log_omega(np.array([0., 1., 1., 1.])))
    np.testing.assert_allclose(weighted_mean(weights, np.array([1., 2., np.nan, 9.]))[0], 4.)
    cube = np.broadcast_to(counts, (4, *counts.shape)).copy()
    cube[0, INDEX['codon'], 0, 0] = 0.
    result, alt = accuracy(cube, weights)
    record, = [r for r in result if r['method'] == 'codon' and r['measure'] == 'contrast']
    assert record['undefined'] == 1 and record['paired_n'] == 3
    np.testing.assert_allclose(record['mae'], 0., atol=1.e-14)
    reference = alt.copy()
    reference[:, :, :] = 0.
    pairs = paired_shifts({'drift': reference, 'signal': alt})
    record, = [r for r in pairs if r['method'] == 'N_moment' and r['measure'] == 'level']
    np.testing.assert_allclose([record[k] for k in ('recovery', 'recovery_low', 'recovery_high')], 1.)
    print('Count pooling, ties, intercept invariance, zeros and paired bootstrap checks passed.')


if __name__ == '__main__':
    checks()
