"""Descriptive log-odds slopes using the original expected N/S as a fixed offset."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, log_expit
from scipy.stats import rankdata


def axes(distance):
    """Use a common distance scale before dropping any uninformative cells."""
    d = np.asarray(distance, dtype=float)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all() or (d < 0.).any():
        raise ValueError('Distances must be a nonempty vector of finite nonnegative numbers.')
    rank = (rankdata(d, method='average') - (len(d) + 1.) / 2.) / len(d)
    spread = d.std()
    path = (d - d.mean()) / spread if np.ptp(d) and spread else np.zeros_like(d)
    return {'rank': rank, 'path': path}


def offset_fit(x, y, z, expected_n, expected_s):
    """Maximize over intercept and slope with a separate check for separation."""
    a, n, s, e, f = [np.asarray(t, dtype=float) for t in (x, y, z, expected_n, expected_s)]
    if a.ndim != 1 or any(t.shape != a.shape or not np.isfinite(t).all() for t in (a, n, s, e, f)):
        raise ValueError('Expected aligned vectors without missing data.')
    if any((t < 0.).any() for t in (n, s, e, f)):
        raise ValueError('Negative count in the distance analysis.')
    deterministic = (e == 0.) | (f == 0.)
    impossible = ((e == 0.) & (n > 0.)) | ((f == 0.) & (s > 0.))
    empty = (n == 0.) & (s == 0.)
    active = ~deterministic & ~empty
    summary = dict(pairs=len(a), active=active.sum(), zero_support=deterministic.sum(),
                   impossible=impossible.sum(), empty=empty.sum(), observed_n=n.sum(), observed_s=s.sum())

    def missing(reason):
        return dict(**summary, status=reason, intercept=np.nan, slope=np.nan, absolute=np.nan,
                    gain=np.nan, residual=np.nan)

    if impossible.any():
        return missing('impossible')
    if not active.any():
        return missing('no_information')
    total_n = n.sum()
    a, n, s = a[active], n[active], s[active]
    if not n.sum() or not s.sum():
        return missing('missing_channel')
    if not np.ptp(a):
        return missing('no_spread')
    xn, xs = a[n > 0.], a[s > 0.]
    if xn.max() <= xs.min() or xs.max() <= xn.min():
        return missing('separation')

    offset = np.log(e[active]) - np.log(f[active])
    anchor = np.log(n.sum()) - np.log(s.sum())
    unit = min(n.sum(), s.sum())

    def residual(eta):
        return n * expit(-eta) - s * expit(eta)

    def profile(slope):
        base = offset + slope * a
        # At either bracket endpoint all fitted probabilities fall on the
        # same side of the common observed proportion, regardless of offset.
        lo, hi = anchor - base.max() - 1., anchor - base.min() + 1.
        intercept = brentq(lambda t: residual(base + t).sum(), lo, hi, xtol=1.e-13)
        eta = base + intercept
        return intercept, eta, residual(eta)

    def direction(slope):
        return profile(slope)[2] @ a / unit

    _, reference, r = profile(0.)
    derivative = r @ a / unit
    if abs(derivative) <= 1.e-14:
        slope = 0.
    else:
        side = np.sign(derivative)
        bound = side
        for _ in range(64):
            if side * direction(bound) <= 0.:
                break
            bound *= 2.
        else:
            raise ArithmeticError('Could not bracket a finite distance slope.')
        slope = brentq(direction, min(0., bound), max(0., bound), xtol=1.e-12)
    intercept, eta, r = profile(slope)
    error = max(abs(r.sum()), abs(r @ a)) / unit
    gain = (n @ (log_expit(eta) - log_expit(reference))
            + s @ (log_expit(-eta) - log_expit(-reference))) / total_n
    if error > 1.e-9 or not np.isfinite([slope, gain, error]).all() or gain < -1.e-11:
        raise ArithmeticError('Unverified distance fit.')
    return dict(**summary, status='ok', intercept=intercept, slope=slope, absolute=abs(slope),
                gain=max(0., gain), residual=error)
