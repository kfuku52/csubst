"""Check the odds estimator against planted effects and direct joint optimization."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from odds import PROPOSALS, STEPS, mixtures, shrink

rng = np.random.default_rng(18317)
count = 240
base = np.exp(rng.normal(0., 1., count))
syn = np.exp(rng.normal(0., 1., count))
change = rng.normal(0., .5, count)
proposal = base * np.exp(change)
train = rng.random(count) < .75
mass = rng.uniform(0., 1., count)
offset = np.log(base / syn)


def planted(weight, intercept):
    y = mass * expit(offset + intercept + weight * change)
    return y, mass - y


for theta, expected, status in [(-.2, 0., 'lower'), (.42, .42, 'interior'), (1.8, 1., 'upper')]:
    for alpha in [-7., -.4, 0., .7, 7.]:
        n, s = planted(theta, alpha)
        value, fit = shrink(base, proposal, syn, train, n, s)
        assert fit.status == status
        np.testing.assert_allclose(fit.value, expected, atol=1.e-9)
        if status == 'interior':
            np.testing.assert_allclose(fit.intercept, alpha, atol=1.e-10)
        np.testing.assert_allclose(value[train].sum(), base[train].sum(), rtol=1.e-13)
        recovered, _ = shrink(base, 15. * proposal, syn, train, n, s)
        np.testing.assert_allclose(recovered, value, rtol=1.e-11)
        n[~train], s[~train] = np.nan, np.inf
        heldout, fit2 = shrink(base, proposal, syn, train, n, s)
        np.testing.assert_array_equal(heldout, value)
        assert fit == fit2

n, s = planted(.7, .8)
for b, flag in [(2. * base, 'flat'), (base, 'flat'), (proposal, 'missing_channel')]:
    outcome = np.zeros_like(s) if flag == 'missing_channel' else s
    raw, fit = shrink(base, b, syn, train, n, outcome)
    np.testing.assert_array_equal(raw, base)
    assert fit.status == flag and fit.value == 0.
i, j = np.flatnonzero(train)[:2]
b, a, f = base.copy(), proposal.copy(), syn.copy()
b[i] = a[i] = f[j] = 0.
raw, fit = shrink(b, a, f, train, n, s)
assert fit.status == 'impossible'
np.testing.assert_array_equal(raw, b)
n[i], s[j] = 0., 0.
out, fit = shrink(b, a, f, train, n, s)
assert out[i] == 0.
np.testing.assert_allclose(fit.value, .7, atol=1.e-10)
try:
    shrink(b, proposal, syn, train, n, s)
except ValueError as exc:
    assert 'support' in str(exc)
else:
    raise AssertionError('Different supports went undetected.')

for _ in range(40):
    y = mass * expit(offset + rng.normal() + rng.uniform(-1., 2.) * change + rng.normal(size=count))
    z = mass - y
    values, fit = shrink(base, proposal, syn, train, y, z)

    def objective(params):
        eta = offset[train] + params[0] + params[1] * change[train]
        error = expit(eta) * mass[train] - y[train]
        return (y[train] @ np.logaddexp(0., -eta) + z[train] @ np.logaddexp(0., eta),
                np.array([error.sum(), error @ change[train]]))

    ref = minimize(objective, [0., .5], bounds=[(None, None), (0., 1.)], jac=True,
                   method='L-BFGS-B', options={'ftol': 1.e-14, 'gtol': 1.e-10, 'maxls': 50})
    assert ref.success
    fitted = [fit.intercept, fit.value]
    np.testing.assert_allclose(fitted, ref.x, atol=1.e-6)
    np.testing.assert_allclose(objective(fitted)[0], ref.fun, atol=1.e-10, rtol=1.e-12)
    assert abs(objective(fitted)[1][0]) < 1.e-10
    assert objective(fitted)[0] <= objective([0., 0.])[0] + 1.e-10

proposals = {k: proposal for k in PROPOSALS}
y, z = planted(.2, .5)
estimates, fits = mixtures(base, proposals, syn, train, y, z)
assert tuple(estimates) == tuple(fits) == STEPS
for name in STEPS:
    np.testing.assert_allclose(estimates[name], estimates['global'], atol=1.e-12)
    if '+' in name:
        assert fits[name].value == 0.
print('Planted odds, support, scale, holdout, nesting and 40 direct optimization checks passed.')
