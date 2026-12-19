"""Check recovery, ties, separation and supported likelihoods for the continuous diagnostic."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from distance_trend import axes, offset_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'structure_prior'))
from distance_summary import continuous


def compare(rng):
    distance = rng.integers(0, 20, size=90)
    e, f, mass = np.exp(rng.normal(size=(3, len(distance))))
    for x in axes(distance).values():
        a, b = rng.uniform(-2., 2., size=2)
        p = expit(np.log(e / f) + a + b*x)
        result = offset_fit(x, mass*p, mass*(1.-p), e, f)
        np.testing.assert_allclose([result['intercept'], result['slope']], [a, b], atol=1.e-10, rtol=0.)
        n, s = rng.random(size=(2, len(x))) * mass
        n[:9], s[9:12] = 0., 0.
        fit = offset_fit(x, n, s, e, f)
        design = np.column_stack([np.ones_like(x), x])
        offset = np.log(e / f)

        def loss(beta):
            eta = offset + design @ beta
            return (n + s) @ np.logaddexp(0., eta) - n @ eta

        def grad(beta):
            p = expit(offset + design @ beta)
            return design.T @ ((n + s) * p - n)

        check = minimize(loss, np.zeros(2), jac=grad, method='BFGS', options={'gtol': 1.e-8})
        assert np.max(np.abs(check.jac)) < 1.e-5
        np.testing.assert_allclose([fit['intercept'], fit['slope']], check.x, rtol=1.e-6, atol=1.e-6)
        earlier = continuous(x, n, s, e, f)
        np.testing.assert_allclose(earlier, fit['slope'], atol=1.e-8, rtol=1.e-8)
        for factor in [1., 1.e-8, 1.e4]:
            alternative = offset_fit(x, s, n, f * factor, e)
            np.testing.assert_allclose(alternative['slope'], -fit['slope'], rtol=1.e-9, atol=1.e-11)
            np.testing.assert_allclose(alternative['gain'] * s.sum(), fit['gain'] * n.sum(), atol=1.e-10)
            np.testing.assert_allclose(alternative['intercept'], -fit['intercept'] - np.log(factor), atol=1.e-10)


def boundaries():
    equal = axes([1., 1., 1.])
    np.testing.assert_array_equal(equal['rank'], 0.)
    np.testing.assert_array_equal(equal['path'], 0.)
    np.testing.assert_allclose(axes([1., 0., 0., 4.])['rank'], [.125, -.25, -.25, .375])
    x = np.arange(4, dtype=float)
    ones = np.ones_like(x)
    assert offset_fit(x, ones, ones, x, ones)['status'] == 'impossible'
    assert offset_fit(x, x, x, x, x)['zero_support'] == 1
    assert offset_fit(x, x, ones, x, ones)['slope'] == 0.
    assert offset_fit(x, 0*x, 0*x, x, x)['status'] == 'no_information'
    assert offset_fit(x, ones, 0*x, ones, ones)['status'] == 'missing_channel'
    assert offset_fit(0*x, x, x, x, x)['status'] == 'no_spread'
    assert offset_fit(x, [1, 0, 0, 0], [0, 1, 1, 1], ones, ones)['status'] == 'separation'
    assert offset_fit(x, [1, 1, 0, 0], [0, 1, 1, 1], ones, ones)['status'] == 'separation'
    near = offset_fit(x, [1, 1, 0, 0], [1.e-12, 1, 1, 1], ones, ones)
    assert near['status'] == 'ok' and near['slope'] < -20.
    for args in [(x, ones, ones, -x, ones), (x, x, x, ones, ones[:3]), (x, x, x, np.nan*x, ones)]:
        try:
            offset_fit(*args)
        except ValueError:
            continue
        raise AssertionError('Invalid input accepted.')


if __name__ == '__main__':
    boundaries()
    rng = np.random.default_rng(79953)
    for _ in range(64):
        compare(rng)
    print('128 known slopes, 128 independent fits, 384 rescalings and boundary cases verified.')
