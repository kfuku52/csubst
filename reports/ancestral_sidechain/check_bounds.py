"""Exercise the envelopes on random weighted mixtures and boundary solutions."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from allocation_bounds import GRID, enclosure

rng = np.random.default_rng(17439)
for i in range(512):
    z = rng.uniform(-1., 1., size=(6, 11))
    if i % 2:
        z = np.sign(z)
    if i % 7 == 0:
        z *= 1.e-3
    if i % 11 == 0:
        z *= 0.
    logp = rng.normal(size=z.shape) * rng.uniform(.1, 10.)
    logp -= logsumexp(logp, axis=1, keepdims=True)
    weight = rng.random(len(z))
    weight /= weight.sum()
    true = rng.choice([-2., -.1, 0., .01, .06, .18, .4, 1.1, 3.9, 4., 8.])
    obs = logp + z * true + rng.normal(size=z.shape) * (i % 3)
    probability = np.exp(obs - logsumexp(obs, axis=1, keepdims=True))
    mean = np.sum(weight[:, None] * probability * z)
    slope = mean - np.sum(weight[:, None] * np.exp(logp) * z)

    def score(t):
        return t * mean - weight @ logsumexp(logp + t * z, axis=1)

    grid = np.array([score(t) for t in GRID])
    result = enclosure(grid)
    optimal = minimize_scalar(lambda x: -score(x), method='bounded', bounds=(0., 4.), options={'xatol': 1.e-10})
    assert optimal.success
    actual = max(-optimal.fun, grid.max())
    assert result['slope_low'] - 1.e-11 <= slope <= result['slope_high'] + 1.e-11
    assert result['lower'] <= actual <= result['upper'] + 1.e-11
    if result['slope_high'] < -1.e-11:
        assert abs(result['upper']) < 1.e-11

for invalid in [np.arange(len(GRID))**3, np.log1p(GRID) + 1., np.full(len(GRID), np.nan)]:
    try:
        enclosure(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid curve accepted.')
print('512 derivative and continuous maximum comparisons passed.')
