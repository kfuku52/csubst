"""Attenuate decay and transferred effects according to background scores by site."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from all_sites import NAMES
from calibration import Fit, calibrate


def reliability(scores):
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Expected a vector of finite site scores.')
    total = scores.sum()
    return max(0., 1. - np.linalg.norm(scores) / total) if total > 0. else 0.


def regularize(y, b, g, original):
    """Shrink the background slope and recompute the normalizer at each site."""
    mask = g >= 0.
    valid = np.where(mask, b, 0.)
    mass = valid.sum(axis=0)
    mean = np.divide(np.einsum('ij,ij->j', valid, g), mass, where=mass > 0., out=np.zeros_like(mass))
    # Subtract the fitted conditional mean first. Its contribution is
    # analytically zero. This also yields exactly zero when y == b,
    # instead of interpreting rounding noise as a positive reliability.
    response = np.where(mask, y, 0.)
    ratio = np.divide(response.sum(axis=0), mass, where=mass > 0., out=np.zeros_like(mass))
    contributions = ((response - valid * ratio) * (mean - g)).sum(axis=0)
    r = reliability(contributions)
    beta = r * original.beta
    center = np.divide(np.einsum('ij,ij->j', valid, np.exp(-beta[0] * g)), mass, out=np.zeros_like(mass),
                       where=mass > 0.)
    return Fit(beta, center), r


def within_pair(y, b, z, active):
    """Fit the sequence-only effect conditional on the N total for each background pair."""
    if b.shape != y.shape or b.ndim != 2 or z.shape != b.shape[1:] or active.shape != b.shape or active.dtype != bool:
        raise ValueError('Unexpected dimensions or support.')
    if ((y > 0.) & (b == 0.)).any():
        raise ValueError('Nonzero observation on an unsupported cell.')
    support = np.where(active, b, 0.)
    other = np.where(active, 0., b).sum(axis=1)
    target = np.where(active, y, 0.).sum(axis=0) * z
    total = y.sum(axis=1)
    mass = b.sum(axis=1)
    mean = np.divide(support @ z, mass, out=np.zeros_like(mass), where=mass > 0.)
    site_score = target - mean @ y
    r = reliability(site_score)
    if site_score.sum() <= 1.e-12 * total.sum():
        return 0., r

    def derivative(t):
        multiplier = np.exp(t * z)
        denom = other + support @ multiplier
        ratio = np.divide(support @ (z * multiplier), denom, out=np.zeros_like(denom), where=denom > 0.)
        return target.sum() - total @ ratio

    if derivative(1.) >= 0.:
        return 1., r
    return brentq(derivative, 0., 1., xtol=1.e-13), r


@dataclass(frozen=True)
class BackgroundFit:
    raw: Fit
    damped: Fit
    global_weight: float
    strength: float
    site_weight: float

    @property
    def h(self):
        return self.strength * self.site_weight

    @classmethod
    def fit(cls, y, base, divergence, eligible, ranks, weights):
        if (y.shape != base.shape or base.ndim != 2 or divergence.shape != y.shape or eligible.shape != y.shape
                or ranks.ndim != 2 or ranks.shape[0] != y.shape[1] or ranks.shape[1] < len(NAMES)):
            raise ValueError('Unexpected background dimensions.')
        if (not all(np.isfinite(x).all() for x in [y, base, divergence, ranks]) or (y < 0.).any()
                or (base < 0.).any() or ((y > 0.) & (base == 0.)).any()):
            raise ValueError('Invalid or unsupported counts in background.')
        original = calibrate(y, base, [divergence])
        damped, r_global = regularize(y, base, divergence, original)
        z = ranks[:, :len(NAMES)] @ weights['site_VA']
        t, r_site = within_pair(y, base * damped.factors([divergence]), z, eligible)
        return cls(original, damped, r_global, t, r_site)

    def parameters(self):
        return dict(raw_slope=self.raw.beta[0], slope=self.damped.beta[0], r_global=self.global_weight,
                    t=self.strength, r_site=self.site_weight, h=self.h)

    def scale(self, weights):
        return {name: self.h * beta for name, beta in weights.items()}
