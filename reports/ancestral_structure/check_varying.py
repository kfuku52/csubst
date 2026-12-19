"""Numerical and holdout checks for location-dependent divergence coefficients."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize

from varying import MODELS, NAMES, PENALTY, RADIUS, SMOOTH, Background, coefficients
from fit_varying import BASES, FIELDS, combine, fit
from all_sites import unmasked_fold


def check_step(u, h):
    for model in MODELS:
        theta = coefficients(u, h, model)
        use = [NAMES.index(k) for k in model]
        np.testing.assert_array_equal(np.delete(theta, use), 0.)
        x = u[use]
        a = h[np.ix_(use, use)] + PENALTY * np.eye(len(use))
        scale = max(1.e-8, np.abs(x).max(), np.abs(a).max())
        faces = np.array(list(product((-1., 1.), repeat=len(use))))

        def loss(t):
            return (.5 * (t @ a @ t) - x @ t) / scale

        opt = minimize(loss, np.zeros(len(use)), jac=lambda t: (a @ t - x) / scale, method='SLSQP',
                       constraints=LinearConstraint(faces, -np.inf, 1.), options={'ftol': 1.e-13})
        assert opt.success and np.abs(theta).sum() <= 1. + 1.e-11
        np.testing.assert_allclose(loss(theta[use]), opt.fun, rtol=0., atol=1.e-10)
        # The first-order condition over a polytope holds at every extreme point.
        grad = x - a @ theta[use]
        assert np.max(np.abs(grad)) - grad @ theta[use] < 1.e-10
        if model in SMOOTH:
            rounded = coefficients(u, h, model, smooth=True)
            point = rounded[use]
            assert np.linalg.norm(point) <= RADIUS + 1.e-11
            assert np.abs(rounded).sum() <= 1. + 1.e-11
            residual = x - a @ point
            assert RADIUS * np.linalg.norm(residual) - residual @ point < 1.e-10
            # A second independent solution using the original nonlinear constraint.
            circle = dict(type='ineq', fun=lambda t: RADIUS**2 - t @ t, jac=lambda t: -2. * t)
            other = minimize(loss, np.zeros(len(use)), jac=lambda t: (a @ t - x) / scale, method='SLSQP',
                             constraints=circle, options={'ftol': 1.e-12})
            assert other.success
            np.testing.assert_allclose(loss(point), other.fun, rtol=0., atol=1.e-10)


def check_moments(rng, s):
    shape = (19, 24)
    g = rng.random(shape)
    g[rng.random(shape) < .15] = -1.
    x = rng.uniform(-.5, .5, size=(shape[1], len(NAMES)))
    b = rng.random(shape)
    y = rng.random(shape)
    g[:, 2] = -1.
    b[:, 4] = 0.
    bg = Background.prepare(s, x, b, g)
    u, h = bg.moments(y)
    use = (g >= 0.) & (b.sum(axis=0) > 0.)
    totals = (b * use).sum(axis=0)
    center = totals @ x / totals.sum()

    def objective(theta):
        rate = s * (1. + (x - center) @ theta)
        logp = -rate * np.maximum(g, 0.)
        denom = (b * use * np.exp(logp)).sum(axis=0)
        return (y[use] @ (logp - np.log(np.where(denom > 0., denom, 1.)))[use]) / y[use].sum()

    delta = 2.e-4
    steps = delta * np.eye(len(NAMES))
    expected = np.array([(objective(a) - objective(-a)) / (2. * delta) for a in steps])
    matrix = np.array([[(objective(a + c) - objective(a - c) - objective(c - a) + objective(-a - c))
                        / (4. * delta**2) for c in steps] for a in steps])
    np.testing.assert_allclose(u, expected, atol=2.e-9, rtol=1.e-7)
    np.testing.assert_allclose(h, -matrix, atol=3.e-8, rtol=1.e-6)
    theta = coefficients(u, h, 'VAP')
    pred = bg.predict(theta, b, g)
    np.testing.assert_allclose(pred.sum(axis=0), b.sum(axis=0), rtol=1.e-13, atol=1.e-14)
    np.testing.assert_array_equal(pred[~use], b[~use])
    rates = s * (1. + (x - center) @ theta)
    np.testing.assert_allclose(bg.slopes(theta), rates, atol=1.e-13)
    np.testing.assert_allclose(totals @ rates, s * totals.sum())
    for key in ['empty', 'unsupported']:
        ref = np.zeros_like(b) if key == 'empty' else b
        dist = g if key == 'empty' else np.full_like(g, -1.)
        blank = Background.prepare(s, x, ref, dist)
        np.testing.assert_array_equal(blank.predict(theta, b, g), b)
        for field in blank.moments(y):
            np.testing.assert_array_equal(field, 0.)
    check_step(u, h)


def check_holdout(rng):
    train = np.arange(41) < 28
    g = rng.random((41, 23))
    b = rng.random(g.shape)
    y = b * np.exp(-3.5 * g) * rng.uniform(.8, 1.2, size=b.shape)
    p = rng.uniform(-1., 1., g.shape[1])
    mapping = (np.ones(len(p), bool), p, p[::-1])
    fold = unmasked_fold(g, g >= 0., train, ~train, mapping)
    a, bg, u, h = fit(y, b, g, fold.x, train)
    zero = bg.predict(np.zeros(len(NAMES)), b[~train], g[~train])
    np.testing.assert_allclose(zero, b[~train] * a.factors([g[~train]]), atol=1.e-13)
    y[~train] *= 100.
    g[~train] = rng.random(g[~train].shape)
    altered = unmasked_fold(g, g >= 0., train, ~train, mapping)
    _, other, alt_u, alt_h = fit(y, b, g, altered.x, train)
    for original, changed in [(u, alt_u), (h, alt_h), (bg.s, other.s), (bg.z, other.z)]:
        np.testing.assert_array_equal(original, changed)

    rows = []
    genes = ['A', 'B', 'C']
    for i, gene in enumerate(genes):
        for label in BASES:
            info = np.r_[bg.s, u * (i - 1), h.ravel()]
            rows.append(dict(dataset=gene, baseline=label, fold_a=0, fold_b=0,
                             **dict(zip(FIELDS, info, strict=True))))
    frame = pd.DataFrame(rows)
    first = pd.DataFrame(combine(frame, genes))
    frame.loc[frame.dataset == 'A', 'u_P'] += 1.
    second = pd.DataFrame(combine(frame, genes))
    pd.testing.assert_frame_equal(first[first.heldout == 'A'], second[second.heldout == 'A'], check_exact=True)
    assert not np.array_equal(first.P, second.P)


def check():
    rng = np.random.default_rng(27731)
    for s in [0., np.log(100.), *rng.uniform(0., np.log(100.), 18)]:
        check_moments(rng, s)
    for _ in range(20):
        a = rng.normal(size=(4, 6))
        check_step(rng.normal(size=4), a @ a.T)
    check_holdout(rng)
    print('Verified 20 derivative pairs, 320 constrained fits, fixed site sums and two holdout levels.')


if __name__ == '__main__':
    check()
