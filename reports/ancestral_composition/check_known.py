"""Independent direct-probability checks of the conditional known-rate experiment."""
import numpy as np
from scipy.special import rel_entr

from known_rates import estimates, features, outcomes, parameters
from conditional import contrasts


def check():
    rng = np.random.default_rng(3409)
    for _ in range(32):
        size, sites = 49, 31
        test = np.arange(size) < 19
        band = np.arange(test.sum()) % 4
        coords = rng.normal(size=(sites, 3)) * 10.
        coords[rng.choice(sites, 2)] = np.nan
        tv = rng.integers(0, 2, (size, sites)).astype(float)
        x, active = features(tv, coords, test)
        field = contrasts(tv, np.ones(tv.shape, bool), coords)
        old, count = field.training(~test)
        np.testing.assert_array_equal(active, count > 0)
        np.testing.assert_allclose(x[:, 4:6], 4. * old.T, atol=1.e-13)
        z = x @ parameters()['VAP']
        a, b = rng.exponential(size=(2, test.sum(), sites))
        row = outcomes(a, b, z, band)
        corrected = b * np.exp(z)
        corrected *= b.sum() / corrected.sum()

        def losses(target, prediction):
            p = target / target.sum()
            q = prediction / prediction.sum()
            return np.array([rel_entr(p, q).sum(), rel_entr(p.sum(axis=1), q.sum(axis=1)).sum()])

        joint, pair = losses(a, b) - losses(a, corrected)
        np.testing.assert_allclose([row['joint_gain'], row['count_gain'], row['allocation_gain']],
                                   [joint, pair, joint - pair], atol=1.e-12)
        effect = np.log([a[band == k].sum() / corrected[band == k].sum() for k in range(4)])
        np.testing.assert_allclose([row['profile_rms'], row['abs_log_ratio']],
                                   [np.std(effect), abs(effect[0]-effect[3])], atol=1.e-12)
    true = rng.exponential(size=(size, sites))
    raw = np.stack([true, true, true])
    fit = list(estimates(raw, x, tv, test, band, dict(none=np.zeros(x.shape[1]))))
    for r in fit:
        np.testing.assert_allclose(list(r.values())[2:], 0., atol=1.e-12)
    print('Verified 32 toy contrasts, KL divergences, allocation and exact null predictions.')


if __name__ == '__main__':
    check()
