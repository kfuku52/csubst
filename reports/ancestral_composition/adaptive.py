"""Calibrate a transported reweighting of sites, then optionally shrink the pair totals."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

DIRECTIONS = ('VA', 'VAP', 'VAS')
MODES = ('joint_', 'split_')
METHODS = [prefix + z for prefix in MODES for z in DIRECTIONS]
COMPARISONS = [(prefix + 'VAP', control) for prefix in MODES
               for control in ['none', 'VAP', prefix + 'VA', prefix + 'VAS']] + [
                   ('split_VAP', 'joint_VAP'), ('split_VA', 'joint_VA')]


def fraction(obs, base, effect):
    """Fit a nonnegative fraction of an exponential tilt conditional on the total count."""
    if obs.ndim != 1 or obs.shape != base.shape or base.shape != effect.shape:
        raise ValueError('Expected three vectors of equal length.')
    if (np.any(obs < 0) or np.any(base < 0) or
            not all(np.isfinite(a).all() for a in [obs, base, effect])):
        raise ValueError('Expected finite effects and nonnegative, finite counts.')
    if ((obs > 0.) & (base == 0.)).any():
        raise ValueError('Expected count is zero at a positive observation.')
    active = base > 0.
    if not obs.sum() or np.ptp(effect[active]) <= 1.e-12:
        return 0.
    # Center for accuracy, including the constant-shift invariant case.
    z = effect[active] - np.average(effect[active], weights=base[active])
    observed = np.average(z, weights=obs[active])
    b = base[active]
    if observed <= 1.e-12:
        return 0.

    def gradient(t):
        weights = b * np.exp(t * z)
        return (weights @ z) / weights.sum() - observed

    if gradient(1.) <= 0.:
        return 1.
    return brentq(gradient, 0., 1., xtol=1.e-13, rtol=1.e-14)


def pair_effect(before, after):
    valid = before > 0.
    if ((after > 0.) != valid).any():
        raise ValueError('An adjusted pair lost or gained support.')
    return np.log(np.divide(after, before, out=np.ones_like(before), where=valid))


@dataclass(frozen=True)
class Strength:
    site: float
    pair: float

    @classmethod
    def fit(cls, y, b, z, mask):
        """All inputs refer to background branches only. Leave missing cells in the denominator."""
        if y.ndim != 2 or y.shape != b.shape or mask.shape != b.shape or mask.dtype != bool or z.shape != b.shape[1:]:
            raise ValueError('Invalid background dimensions.')
        if (y < 0.).any() or (b < 0.).any() or ((y > 0.) & (b == 0.)).any():
            raise ValueError('Invalid or unsupported cell in background counts.')
        supported = np.where(mask, b, 0.)
        base = np.r_[supported.sum(axis=0), b[~mask].sum()]
        obs = np.r_[np.where(mask, y, 0.).sum(axis=0), y[~mask].sum()]
        t = fraction(obs, base, np.r_[z, 0.])
        if t == 0.:
            return cls(0., 0.)
        original = b.sum(axis=1)
        adjusted = supported @ np.exp(t * z) + np.where(mask, 0., b).sum(axis=1)
        u = fraction(y.sum(axis=1), original, pair_effect(original, adjusted))
        return cls(t, u)

    def apply(self, base, z, mask):
        """Return the joint and split expectations, preserving pooled focal mass in each."""
        if base.ndim != 2 or base.shape != mask.shape or z.shape != base.shape[1:] or mask.dtype != bool:
            raise ValueError('Invalid focal dimensions.')
        if not (0. <= self.site <= 1. and 0. <= self.pair <= 1.):
            raise ValueError('Strengths must be fractions.')
        if self.site == 0. or not base.sum():
            return base, base
        moved = base * np.where(mask, np.exp(self.site * z), 1.)
        joint = moved * (base.sum() / moved.sum())
        if self.pair == 1.:
            return joint, joint
        before, after = base.sum(axis=1), moved.sum(axis=1)
        # The same row-wise multiplier at all sites leaves the conditional
        # site probabilities unchanged within a pair.
        d = pair_effect(before, after)
        split = moved * np.exp((self.pair - 1.) * d)[:, None]
        split *= base.sum() / split.sum()
        return joint, split
