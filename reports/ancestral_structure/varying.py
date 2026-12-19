"""Let the strength of global decay vary across residues at fixed mean slope."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import brentq

NAMES = 'VAPS'
MODELS = ['VA', 'VAP', 'VAS', 'P', 'S']
SMOOTH = ['VA', 'VAP', 'VAS']
PENALTY = .0001
RADIUS = 1. / np.sqrt(3.)


def constrained_step(u, h):
    """Maximize u' t - t' h t / 2 in a low-dimensional unit L1 ball."""
    unconstrained = np.linalg.solve(h, u)
    if np.linalg.norm(unconstrained, ord=1) <= 1.:
        return unconstrained
    # On each face the solution, if internal to that face, is the
    # equality-constrained stationary point. Include all lower-dimensional faces.
    best, objective = None, -np.inf
    for signs in product((-1, 0, 1), repeat=len(u)):
        sign = np.array(signs)
        active = sign != 0
        if not active.any():
            continue
        a = sign[active]
        matrix = h[np.ix_(active, active)]
        free, shifted = np.linalg.solve(matrix, np.column_stack((u[active], a))).T
        point = free - shifted * ((a @ free - 1.) / (a @ shifted))
        if (point * a < 0.).any():
            continue
        value = u[active] @ point - .5 * (point @ matrix @ point)
        if value > objective:
            objective = value
            best = np.zeros(len(u))
            best[active] = point
    if best is None or not np.isclose(np.abs(best).sum(), 1., rtol=0., atol=1.e-11):
        raise RuntimeError('Failed to find a constrained step.')
    return best


def smooth_step(u, h):
    """Solve the quadratic on a Euclidean ball by its nonnegative dual multiplier."""
    def step(t):
        return np.linalg.solve(h + t * np.eye(len(u)), u)

    def excess(t):
        return np.linalg.norm(step(t)) - RADIUS

    if excess(0.) <= 0.:
        return step(0.)
    # For positive definite h, ||(h + t I)^(-1) u|| <= ||u|| / t at positive t.
    return step(brentq(excess, 0., np.linalg.norm(u) / RADIUS, xtol=1.e-16))


def coefficients(u, h, model, *, smooth=False):
    if model not in MODELS:
        raise ValueError('Unsupported varying-slope model.')
    use = [NAMES.index(term) for term in model]
    matrix = h[np.ix_(use, use)] + PENALTY * np.eye(len(use))
    theta = np.zeros(len(NAMES))
    step = smooth_step if smooth else constrained_step
    theta[use] = step(u[use], matrix)
    return theta


@dataclass
class Background:
    s: float
    z: np.ndarray
    b: np.ndarray
    w: np.ndarray
    g: np.ndarray

    @classmethod
    def prepare(cls, s, ranks, b, g):
        x = ranks[:, :len(NAMES)]
        if (not (0. <= s <= np.log(100.) + 1.e-12) or x.shape != (b.shape[1], len(NAMES))
                or b.shape != g.shape or not np.isfinite(x).all() or np.any(np.abs(x) > .5)
                or not np.isfinite(g).all() or not np.isfinite(b).all() or (b < 0.).any()):
            raise ValueError('Invalid profiles, features or decay slope.')
        b = np.where(g >= 0., b, 0.)
        w = b.sum(axis=0)
        z = x - np.average(x, axis=0, weights=w) if w.sum() else np.zeros_like(x)
        return cls(s, z, b, w, g)

    def moments(self, y):
        """Gradient and negative Hessian of the mean conditional log likelihood at constant s."""
        if y.shape != self.g.shape or not np.isfinite(y).all() or (y < 0.).any():
            raise ValueError('Invalid observed N.')
        y = np.where((self.g >= 0.) & (self.w > 0.), y, 0.)
        if not y.sum() or self.s == 0.:
            return np.zeros(len(NAMES)), np.zeros((len(NAMES), len(NAMES)))
        e = self.b * np.exp(-self.s * self.g)
        e = np.divide(e, e.sum(axis=0), where=self.w > 0., out=np.zeros_like(e))
        mean = np.einsum('ij,ij->j', e, self.g)
        residual = mean - self.g
        variance = np.einsum('ij,ij,ij->j', e, residual, residual)
        score = np.einsum('ij,ij->j', y, residual)
        curvature = y.sum(axis=0) * variance
        u = self.s * (self.z.T @ score) / y.sum()
        h = self.s**2 * (self.z.T @ (self.z * curvature[:, None])) / y.sum()
        return u, h

    def slopes(self, theta):
        if not np.isfinite(theta).all() or np.abs(theta).sum() > 1. + 1.e-11:
            raise ValueError('Coefficients outside the L1 bound.')
        site = self.s * (1. + self.z @ theta)
        if self.w.sum():
            np.testing.assert_allclose(self.w @ site / self.w.sum(), self.s, atol=1.e-12, rtol=1.e-12)
        if (site < -1.e-11).any() or (site > 2. * self.s + 1.e-11).any():
            raise ValueError('Invalid slope.')
        return site

    def predict(self, theta, base, divergence):
        slopes = self.slopes(theta)
        adjusted = (self.b * np.exp(-slopes * self.g)).sum(axis=0)
        center = np.divide(adjusted, self.w, where=self.w > 0., out=np.zeros_like(self.w))
        valid = (divergence >= 0.) & (center > 0.)
        factor = np.divide(np.exp(-slopes * divergence), center,
                           where=valid, out=np.ones_like(divergence, dtype=float))
        return base * factor
