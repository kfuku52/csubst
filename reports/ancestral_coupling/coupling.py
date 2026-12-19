"""Bound the excess N matches by coupling the two normalized destination profiles."""
from dataclasses import dataclass

import numpy as np

MAPS = ('constant', 'global', 'contact', 'sequence', 'shuffle')


@dataclass(frozen=True)
class Coefficient:
    value: float
    status: str
    target: float


def components(profiles, pairs, moment=None, chunk=32):
    """Independent overlap B and available excess H-B for each pair and site."""
    shape = len(pairs), profiles.shape[1]
    base, gap = np.empty(shape), np.empty(shape)
    if not np.isfinite(profiles).all() or (profiles < 0).any():
        raise ValueError('Expected a finite nonnegative profile.')
    if moment is not None and (not np.isfinite(moment).all() or (moment < 0).any()):
        raise ValueError('Expected finite nonnegative site factors.')
    mass = profiles.sum(axis=-1)
    for start in range(0, len(pairs), chunk):
        loc = slice(start, start + chunk)
        a, b = pairs[loc].T
        u, v = profiles[a], profiles[b]
        base[loc] = np.einsum('ijk,ijk->ij', u, v)
        high = np.minimum(u * mass[b, :, None], v * mass[a, :, None]).sum(axis=-1)
        gap[loc] = np.maximum(high - base[loc], 0.)
    if moment is not None:
        base *= moment
        gap *= moment
    return base, gap


def agreement(x):
    """Turn dissimilarities into agreement, respecting the matched support mask."""
    maps = {}
    supported = x['contact'] >= 0
    for name in MAPS:
        if name == 'constant':
            maps[name] = supported.astype(float)
            continue
        d = x[name]
        if not (np.isfinite(d).all() and (d <= 1. + 1.e-12).all() and np.array_equal(d >= 0, supported)):
            raise ValueError('Agreement maps require common support and valid total variation distances.')
        maps[name] = np.where(supported, np.maximum(0., 1. - d), 0.)
    return maps


def fit(y, z, syn, base, available):
    """Estimate the coupling from five background totals. Scores never enter this step."""
    values = np.array([y, z, syn, base, available], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid background counts.')
    if z == 0 or syn == 0:
        return Coefficient(0., 'no_s', np.nan)
    target = (y / z) * syn
    if available == 0:
        return Coefficient(0., 'no_gap', target)
    unconstrained = (target - base) / available
    if unconstrained <= 0:
        return Coefficient(0., 'lower', target)
    if unconstrained >= 1:
        return Coefficient(1., 'upper', target)
    return Coefficient(unconstrained, 'interior', target)


def calibrate(base, gap, maps, train, counts):
    """Fit on background rows. Return the scale control and the five mixing coefficients."""
    y, z, s = (float(a[train].sum()) for a in counts)
    level = float(base[train].sum())
    coefs = {}
    for name in MAPS:
        available = np.einsum('ij,ij->', gap[train], maps[name][train])
        coefs[name] = fit(y, z, s, level, available)
    target = coefs['constant'].target
    scale = target / level if np.isfinite(target) and level > 0 else np.nan
    return scale, coefs


def allocation_gain(y, base, new):
    """Change in match allocation score within a pair, conditioning on the observed total."""
    original = base.sum(axis=1)
    result = new.sum(axis=1)
    valid = (base > 0) & (new > 0)
    log_ratio = np.divide(new, base, out=np.ones_like(base), where=valid)
    pair_ratio = np.divide(result, original, out=np.ones_like(result), where=original > 0)
    gain = np.einsum('ij,ij->i', y, np.log(log_ratio)) - y.sum(axis=1) * np.log(pair_ratio)
    gain[(~valid & (y > 0)).any(axis=1)] = np.nan
    return gain
