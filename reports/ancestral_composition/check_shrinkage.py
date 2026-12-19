"""Compare attenuated profile scores with explicit conditional likelihoods."""
import numpy as np
from scipy.optimize import minimize_scalar

from shrinkage import BackgroundFit, reliability, within_pair
from all_sites import structural, unmasked_fold, divergence


def check():
    rng = np.random.default_rng(729667)
    assert reliability(np.ones(4)) == .5
    for x in [[0., 0.], [-.3, .1], [0., 1.], [1., -.1]]:
        assert reliability(np.array(x)) == 0.
    for i in range(60):
        b, y = rng.exponential(size=(2, 52, 28))
        g = rng.random(b.shape)
        g[rng.random(b.shape) < .2] = -1.
        g[:, 0] = -1.
        active = rng.random(b.shape) < .7
        b[:, 1], y[:, 1] = 0., 0.
        y[0], b[0] = 0., 0.
        z = rng.normal(size=b.shape[1])
        effect = active * z
        true = rng.uniform(.1, .9)
        known = b * np.exp(true * effect)
        fitted, _ = within_pair(known, b, z, active)
        np.testing.assert_allclose(fitted, true, rtol=0., atol=1.e-12)
        active[2] = False
        effect = active * z
        t, r = within_pair(y, b, z, active)

        def loss(h):
            tilted = b[1:] * np.exp(h * effect[1:])
            total = y[1:] * (h * effect[1:] - np.log(tilted.sum(axis=1, keepdims=True)))
            return -total.sum() / y.sum()

        opt = minimize_scalar(loss, bounds=(0., 1.), method='bounded', options=dict(xatol=1.e-13))
        np.testing.assert_allclose(loss(t), min(loss(0.), loss(1.), opt.fun), atol=1.e-12)
        mean = np.array([np.average(v, weights=row) if row.sum() else 0.
                         for v, row in zip(effect, b, strict=True)])
        direct = (y * (effect - mean[:, None])).sum(axis=0)
        np.testing.assert_allclose(r, reliability(direct), rtol=1.e-12, atol=1.e-13)
        np.testing.assert_allclose(r, reliability(direct * 123.), rtol=1.e-12, atol=1.e-13)

        ranks = rng.uniform(-.5, .5, (len(z), 4))
        weights = {'site_VA': np.array([3., .1, 0., 0.]), 'site_VAP': rng.normal(size=4)}
        fit = BackgroundFit.fit(y, b, g, active, ranks, weights)
        assert 0. <= fit.h <= 1.
        tilt = fit.damped.factors([g])
        np.testing.assert_array_equal(tilt[g < 0.], 1.)
        np.testing.assert_allclose((b * tilt).sum(axis=0), b.sum(axis=0), rtol=1.e-12)
        contribution = []
        for j in range(len(z)):
            take = g[:, j] >= 0.
            count = b[take, j]
            if count.sum():
                values = g[take, j]
                center = np.average(values, weights=count)
                contribution.append(np.dot(y[take, j], center - values))
            else:
                contribution.append(0.)
        np.testing.assert_allclose(fit.global_weight, reliability(np.array(contribution)), atol=1.e-13)
        for direction, beta in fit.scale(weights).items():
            np.testing.assert_array_equal(beta, weights[direction] * fit.h)
        empty = BackgroundFit.fit(np.zeros_like(y), b, g, active, ranks, weights)
        exact = BackgroundFit.fit(b, b, g, active, ranks, weights)
        for candidate in [empty, exact]:
            assert candidate.h == 0. and candidate.damped.beta[0] == 0. and candidate.global_weight == 0.
            np.testing.assert_allclose(candidate.damped.factors([g]), 1., atol=1.e-14)

        # A realistic training/test split. Altering the structure has
        # no effect on the strength transferred to all models.
        tv = rng.random(y.shape)
        valid = rng.random(y.shape) > .1
        test = rng.random(len(y)) > .5
        params = []
        for mapping in [None, structural(rng.normal(size=(len(z), 3)))]:
            fold = unmasked_fold(tv, valid, ~test, test, mapping)
            fitted = BackgroundFit.fit(y[~test], b[~test], divergence(tv, valid)[~test],
                                       valid[~test], fold.x, weights)
            params.append(fitted.parameters())
        assert params[0] == params[1]
    print('Verified 60 conditional fits, both score decompositions, invariance and limiting cases.')


if __name__ == '__main__':
    check()
