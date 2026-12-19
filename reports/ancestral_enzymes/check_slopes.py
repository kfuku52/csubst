"""Independent likelihood checks on the nonnegative, common-limit and fixed-sum fits."""
import numpy as np
from scipy.optimize import minimize

from slopes import LIMIT, TERMS, fit_models, fixed_sum


def objective(y, e, maps, coefficients):
    linear = sum(a * b for a, b in zip(maps, coefficients, strict=True))
    total = 0.
    for j in range(y.shape[1]):
        ok = maps[0][:, j] >= 0.
        if not e[ok, j].sum():
            continue
        mass = e[ok, j] * np.exp(-linear[ok, j])
        total -= y[ok, j] @ np.log(mass / mass.sum())
    return total / y.sum()


def check(rng, index):
    shape = (13, 9)
    e = rng.random(shape)
    e[:, -1] = 0.
    x = {name: rng.random(shape) for name in ['global', *TERMS]}
    if index % 5 == 0:
        x['shuffle'] = x['global'].copy()
    signs = rng.uniform(-3., 9., 2)
    y = e * np.exp(-x['global'] * signs[0] - x['contact'] * signs[1])
    y *= rng.uniform(.8, 1.2, shape)
    missing = rng.random(shape) < .03
    for v in x.values():
        v[missing] = -1.
    fits = {key: (names, model) for key, names, model in fit_models(y, e, x)}
    limit = fits['global'][1].beta[0]
    binding = 0
    for key, (names, model) in fits.items():
        maps = [x[name] for name in names]
        constraints = []
        k = len(names)
        start = np.ones(k)
        assert (model.beta >= 0.).all() and (model.beta <= LIMIT).all()
        if key.startswith('common_'):
            binding += int(np.isclose(model.beta.sum(), LIMIT))
            assert model.beta.sum() <= LIMIT + 1.e-13
            constraints.append(dict(type='ineq', fun=lambda v: LIMIT - v.sum()))
        elif key.startswith('fixed_'):
            np.testing.assert_allclose(model.beta.sum(), limit, rtol=0., atol=1.e-13)
            constraints.append(dict(type='eq', fun=lambda v: limit - v.sum()))
            start = np.full(k, limit / k)
        fit = minimize(lambda v: objective(y, e, maps, v), start, method='SLSQP',
                       bounds=[(0., LIMIT)] * k, constraints=constraints,
                       options={'ftol': 1.e-12, 'maxiter': 500})
        if not fit.success:
            raise ValueError(fit.message)
        np.testing.assert_allclose(objective(y, e, maps, model.beta), fit.fun, rtol=0., atol=2.e-10)
        factors = model.factors(maps)
        assert (factors[missing] == 1.).all() and (factors[:, -1] == 1.).all()
        np.testing.assert_allclose((e * factors).sum(axis=0), e.sum(axis=0), rtol=1.e-13, atol=1.e-14)
        if key == 'fixed_shuffle' and index % 5 == 0:
            np.testing.assert_allclose(factors, fits['global'][1].factors([x['global']]), atol=1.e-13)
    return binding


if __name__ == '__main__':
    rng = np.random.default_rng(2179)
    hits = sum(check(rng, j) for j in range(32))
    assert 0 < hits < 32 * len(TERMS)
    a = np.ones((4, 5))
    empty = fixed_sum(a * 0., a, [a, a], 0.)
    np.testing.assert_array_equal(empty.factors([a, a]), a)
    print('352 call-by-call comparisons with constrained optimization verified,', hits, 'binding totals.')
