"""Use held-out conditional N/S odds to evaluate a structural change of shape."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp


PROPOSALS = ('global', 'contact', 'sequence', 'shuffle')
STEPS = ('global', 'contact', 'global+contact', 'global+sequence', 'global+shuffle')


@dataclass(frozen=True)
class Weight:
    value: float
    status: str
    intercept: float = np.nan
    log_scale: float = 0.


def profile(y, s, offset, change):
    """Profile the intercept for each slope, then solve the monotone score."""
    n, m = y.sum(), s.sum()
    if n <= 0. or m <= 0.:
        return Weight(0., 'missing_channel')
    # Use the smaller channel to retain accuracy for extreme odds.
    total = (y + s) / min(n, m)
    minority = (y if n <= m else s) / min(n, m)
    sign = 1. if n <= m else -1.
    log_odds = np.log(n) - np.log(m)
    centered = change - np.average(change, weights=total)

    def derivative(theta):
        x = offset + theta * change

        def residual(alpha):
            return sign * (total * expit(sign * (alpha + x)) - minority)

        # At both ends every fitted probability is on the same side
        # of the pooled fraction. One extra log unit covers roundoff.
        alpha = brentq(lambda a: residual(a).sum(), log_odds - x.max() - 1.,
                       log_odds - x.min() + 1., xtol=1.e-13, rtol=1.e-14)
        return residual(alpha) @ centered, alpha

    first, alpha = derivative(0.)
    if np.ptp(change) < 1.e-12:
        return Weight(0., 'flat', alpha)
    if first >= -1.e-12:
        return Weight(0., 'lower', alpha)
    last, alpha = derivative(1.)
    if last <= 0.:
        return Weight(1., 'upper', alpha)
    theta = brentq(lambda t: derivative(t)[0], 0., 1., xtol=1.e-12)
    return Weight(theta, 'interior', derivative(theta)[1])


def shrink(base, proposal, expected_s, train, observed_n, observed_s):
    """Fit only on training rows. Return predictions at the original background scale."""
    b, a, f = (np.asarray(v, dtype=float) for v in [base, proposal, expected_s])
    if b.ndim != 1 or train.shape != b.shape or train.dtype != bool or not train.any():
        raise ValueError('Expected a nonempty training mask on the pair axis.')
    y, s = (np.asarray(v, dtype=float)[train] for v in [observed_n, observed_s])
    for v in (b, a, f, y, s):
        if not np.isfinite(v).all() or (v < 0).any():
            raise ValueError('Counts must be finite and nonnegative.')
    if a.shape != b.shape or f.shape != b.shape or np.any((a > 0) != (b > 0)):
        raise ValueError('The proposal and starting prediction must share the same support.')
    if ((b[train] == 0) & (y > 0)).any() or ((f[train] == 0) & (s > 0)).any():
        return b.copy(), Weight(0., 'impossible')
    active = (b[train] > 0) & (f[train] > 0) & ((y + s) > 0)
    lb = np.log(b[train][active])
    result = profile(y[active], s[active], lb - np.log(f[train][active]), np.log(a[train][active]) - lb)
    if result.value == 0.:
        return b.copy(), result

    support = b > 0
    training = train[support]
    ref = np.log(b[support])
    moved = (1. - result.value) * ref + result.value * np.log(a[support])
    scale = logsumexp(ref[training]) - logsumexp(moved[training])
    out = np.zeros_like(b)
    out[support] = np.exp(moved + scale)
    if not np.isfinite(out).all() or (out[support] <= 0.).any():
        raise ArithmeticError('Unsupported numerical range of adjusted expectations.')
    return out, Weight(result.value, result.status, result.intercept, scale)


def mixtures(base, proposals, expected_s, train, observed_n, observed_s):
    """Fit two single predictors and three increments to the fitted global prediction."""
    values, weights = {}, {}
    for name in STEPS:
        start = values['global'] if '+' in name else base
        candidate = proposals[name.split('+')[-1]]
        values[name], weights[name] = shrink(start, candidate, expected_s, train, observed_n, observed_s)
    return values, weights
