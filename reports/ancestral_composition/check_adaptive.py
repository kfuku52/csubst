"""Check the two-stage reweighting against independent scalar optimization."""
import numpy as np
from scipy.optimize import minimize_scalar

from adaptive import Strength, fraction
from known_rates import parameters


def optimum(y, b, z):
    def loss(t):
        moved = b * np.exp(t * z)
        return -np.sum(y * np.log(moved / moved.sum())) / y.sum()

    result = minimize_scalar(loss, method='bounded', bounds=(0., 1.), options={'xatol': 1.e-12})
    if not result.success:
        raise AssertionError(result.message)
    candidates = [0., result.x, 1.]
    return min(candidates, key=loss), loss


def check():
    assert fraction(np.zeros(3), np.zeros(3), np.zeros(3)) == 0.
    assert fraction(np.ones(3), np.ones(3), np.arange(3.)) == 0.
    assert fraction(np.arange(3.), np.ones(3), np.ones(3)) == 0.
    rng = np.random.default_rng(24737)
    for i in range(80):
        y, b = rng.exponential(size=(2, 35, 29))
        mask = rng.random(b.shape) > .2
        z = rng.normal(size=b.shape[1])
        effect = np.where(mask, z, 0.)
        if i % 2:
            t = rng.uniform(.1, .9)
            y = b * np.exp(t * effect) * rng.uniform(.01, 10.)
            planted = Strength.fit(y, b, z, mask)
            np.testing.assert_allclose([planted.site, planted.pair], [t, 1.], atol=1.e-10, rtol=1.e-10)
        estimate = Strength.fit(y, b, z, mask)
        t, loss = optimum(y, b, effect)
        np.testing.assert_allclose(loss(t), loss(estimate.site), atol=1.e-12, rtol=0.)
        original = b.sum(axis=1)
        shifted = (b * np.exp(estimate.site * effect)).sum(axis=1)
        u, pair_loss = optimum(y.sum(axis=1), original, np.log(shifted / original))
        np.testing.assert_allclose(pair_loss(u), pair_loss(estimate.pair), atol=1.e-12, rtol=0.)
        # A separate focal matrix, including a row with zero expectation.
        base, valid = b[:13].copy()[::-1], mask[:13][::-1]
        base[2] = 0.
        for fitted in [estimate, Strength(.73, .31), Strength(.81, 0.), Strength(0., 1.)]:
            joint, split = fitted.apply(base, z, valid)
            for updated in [joint, split]:
                np.testing.assert_allclose(updated.sum(), base.sum(), rtol=1.e-12)
                np.testing.assert_array_equal(updated == 0., base == 0.)
            expected = base * np.exp(fitted.site * np.where(valid, z, 0.))
            ok = base.sum(axis=1) > 0.
            by_site = expected[ok] / expected[ok].sum(axis=1, keepdims=True)
            totals = base[ok].sum(axis=1)**(1. - fitted.pair) * expected[ok].sum(axis=1)**fitted.pair
            target = by_site * (totals / totals.sum() * base.sum())[:, None]
            np.testing.assert_allclose(split[ok], target, rtol=1.e-12)
    assert len(parameters()) >= 3
    b[1, 2] = 0.
    try:
        Strength.fit(y, b, z, mask)
    except ValueError:
        pass
    else:
        raise AssertionError('An unreachable positive cell must fail.')
    print('Checked 80 adaptive fits, direct scalar optima, planted strengths and zero-exposure pairs.')


if __name__ == '__main__':
    check()
