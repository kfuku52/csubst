"""Check the driver interaction against a scalar calculation on paired seed draws."""
import numpy as np

from driver import contrast, losses
from panel_score import METHODS, frequencies


def check():
    rng = np.random.default_rng(1047)
    n = 17
    draws = 307
    weights = frequencies(n, np.random.default_rng(729), draws)
    indices = np.random.default_rng(729).integers(n, size=(draws, n))
    cubes = {k: rng.lognormal(size=(n, len(METHODS), 4, 4)) for k in ('contact', 'random')}
    # Drop one simulated control only from comparisons where that
    # band matters. There is still positive mass for the overall level.
    cubes['contact'][0, METHODS.index('sequence'), 0, 0] = 0.
    cubes['random'][1, METHODS.index('contact'), 3, 1] = 0.
    # Equal multiplicative bias cancels in the shape and near/far contrast.
    demo = cubes['contact'][:, :2].copy()
    demo[:, 1] = demo[:, 0]
    demo[:, 1, :, 2] *= np.exp(.42)
    np.testing.assert_allclose(losses(demo, 0)[:, 1], np.tile([.42, 0., 0.], (n, 1)), atol=1.e-14)

    def logw(a):
        if min(a) <= 0.:
            return np.nan
        return np.log((a[0] / a[2]) / (a[1] / a[3]))

    def metric(a):
        return np.array([logw(x[0]) - logw(x[3]) for x in a])

    expected = []
    for cube in cubes.values():
        per_seed = []
        for seed in cube:
            y = metric(seed)
            d = np.abs(y - y[METHODS.index('target')])
            per_seed.append(d[METHODS.index('sequence')] - d[METHODS.index('contact')])
        expected.append(np.array(per_seed))
    direct = expected[0] - expected[1]
    means = np.nanmean(direct[indices], axis=1)
    row, = [r for r in contrast(METHODS, cubes, weights)
            if r['metric'] == 'contrast' and r['scenario'] == 'contact_minus_random' and
            r['candidate'] == 'contact' and r['control'] == 'sequence']
    assert row['undefined'] == 2 and row['valid'] == n - 2
    np.testing.assert_allclose(row['gain'], np.nanmean(direct))
    np.testing.assert_allclose([row['low'], row['high']], np.quantile(means, [.025, .975]))
    print('Known scale, incomplete quartiles and paired driver differences verified.')


if __name__ == '__main__':
    check()
