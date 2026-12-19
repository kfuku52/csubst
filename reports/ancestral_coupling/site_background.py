"""Transfer a fixed site tilt from background branches to a single set of focal pairs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from coupling import allocation_gain

WIDTH = 8.
GAMMA = -4.
SWAP_SEED = 73129
LABELS = ('site_background', 'site_background_swap')


@dataclass
class Mirrored:
    effect: np.ndarray   # orientation, pair, codon
    support: np.ndarray  # pair, codon

    def training(self, train):
        """Average only over eligible background comparisons, including valid zeroes."""
        count = self.support[train].sum(axis=0)
        total = np.einsum('kpi,p->ki', self.effect, train.astype(float))
        return np.divide(total, count, out=np.zeros_like(total), where=count > 0), count


def contrasts(distance, valid, xyz):
    """Compute an 8 Å Gaussian contrast and one shared swap per center and offset."""
    if valid.shape != distance.shape or distance.ndim != 2 or xyz.shape != (distance.shape[1], 3):
        raise ValueError('Inconsistent dimensions in the site comparison.')
    if valid.dtype != bool or not np.isfinite(distance[valid]).all():
        raise ValueError('Expected finite divergence on supported cells.')
    length = distance.shape[1]
    use = np.isfinite(xyz).all(axis=1)
    distances = cdist(xyz, xyz)
    rng = np.random.default_rng(SWAP_SEED)
    tv = np.ascontiguousarray(distance.T)
    observed = np.ascontiguousarray(valid.T)
    result = np.zeros((2, length, len(distance)))
    support = np.zeros_like(observed)
    for i in np.flatnonzero(use):
        offsets = np.arange(3, min(i + 1, length - i))
        offsets = offsets[use[i - offsets] & use[i + offsets]]
        if not len(offsets):
            continue
        left, right = i - offsets, i + offsets
        swap = rng.choice([-1., 1.], size=len(offsets))
        a, b = [np.exp(-.5 * (distances[i, j] / WIDTH)**2) for j in [left, right]]
        keep = observed[i] & observed[left] & observed[right]
        support[i] = keep.any(axis=0)
        diff = np.where(keep, tv[right] - tv[left], 0.)
        denom = 1. + (a + b) @ keep
        result[:, i] = np.stack([a - b, (a - b) * swap]) @ diff / denom
    return Mirrored(result.transpose(0, 2, 1), support.T)


def tilt(base, means, support):
    """Change the allocation of expected N without changing its sum over the focal set."""
    if means.shape != (base.shape[1],) or support.shape != base.shape:
        raise ValueError('Inconsistent site dimensions.')
    if not np.isfinite(base).all() or (base < 0.).any() or not np.isfinite(means).all():
        raise ValueError('Expected nonnegative finite site counts and finite contrasts.')
    proposed = base * np.where(support, np.exp(GAMMA * means), 1.)
    mass = proposed.sum()
    factor = base.sum() / mass if mass > 0. else 1.
    proposed *= factor
    np.testing.assert_allclose(proposed.sum(), base.sum(), rtol=1.e-12, atol=1.e-14)
    return proposed, factor


def count_gain(y, base, updated):
    """Pair Poisson score change per observed match, relative to global decay."""
    obs = y.sum(axis=1)
    b, a = base.sum(axis=1), updated.sum(axis=1)
    positive = obs > 0.
    if not positive.any() or (b[positive] <= 0.).any() or (a[positive] <= 0.).any():
        return np.nan
    return (obs[positive] @ np.log(a[positive] / b[positive]) - (a - b).sum()) / obs.sum()


@dataclass
class Background:
    means: np.ndarray
    count: np.ndarray
    eligible: np.ndarray

    @classmethod
    def fit(cls, distance, valid, xyz, test):
        maps = contrasts(distance, valid, xyz)
        means, count = maps.training(~test)
        support = maps.support[test] & (count > 0)
        return cls(means, count, support)

    def apply(self, label, base, observed):
        tables = dict(baseline=label, site=np.arange(1, len(self.count) + 1),
                      background_pairs=self.count, focal_pairs=self.eligible.sum(axis=0),
                      observed_n=observed.sum(axis=0), decay_global=base.sum(axis=0))
        values, coefs = {}, []
        for name, mean in zip(LABELS, self.means, strict=True):
            prediction, scale = tilt(base, mean, self.eligible)
            tables[name + '_mean'] = mean
            tables[name] = prediction.sum(axis=0)
            values[name] = prediction.sum(axis=1)
            mass = observed.sum()
            gain = allocation_gain(observed, base, prediction).sum() / mass if mass > 0. else np.nan
            coefs.append(dict(baseline=label, model=name, coefficient=GAMMA, status='fixed', scale=scale,
                              count_gain_global=count_gain(observed, base, prediction), allocation_gain_global=gain))
        return values, coefs, pd.DataFrame(tables)
