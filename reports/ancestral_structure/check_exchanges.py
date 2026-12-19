"""Check partner exchanges by direct enumeration of four distinct vertices."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from exchanges import LIMITS, NAMES, PENALTY, comparisons, fit, predict, solve, statistics


def brute(pairs):
    lookup = {tuple(sorted(edge)): i for i, edge in enumerate(pairs)}
    for a, b, c, d in combinations(np.unique(pairs), 4):
        links = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
        complete = [(lookup[i], lookup[j]) for i, j in links if i in lookup and j in lookup]
        for one, two in combinations(complete, 2):
            yield *one, *two


def canonical(t):
    i, j, k, m = t
    return tuple(sorted([tuple(sorted([i, j])), tuple(sorted([k, m]))]))


def enumeration(rng):
    for n in range(4, 15):
        edges = np.array(list(combinations(range(n), 2)))
        for mask in [np.ones(len(edges), dtype=bool), rng.uniform(size=len(edges)) < .75,
                     (edges[:, 0] < n//2) & (edges[:, 1] >= n//2)]:
            subset = rng.permutation(edges[mask])
            subset[::2] = subset[::2, ::-1]
            exact = sorted(canonical(t) for t in brute(subset))
            found = [canonical(t) for block in comparisons(subset) for t in zip(*block, strict=True)]
            assert sorted(found) == exact


def objective(rng):
    pairs = np.array(list(combinations(range(8), 2)))
    block = np.zeros(len(pairs), dtype=int)
    y, b = rng.uniform(.1, 2., size=(2, len(pairs)))
    x = rng.normal(size=(len(pairs), 3)) / 4.
    beta = np.eye(3)
    n, mass, u, h, gains = statistics(pairs, block, y, b, x, beta)
    assert n == 3 * 70
    i, j, k, m = np.asarray(list(brute(pairs))).T
    y1, y2 = y[i]*y[j], y[k]*y[m]
    np.testing.assert_allclose((y1 + y2).sum(), mass)

    def score(e):
        a, c = e[i]*e[j], e[k]*e[m]
        return np.log(a/(a+c)) @ y1 + np.log(c/(a+c)) @ y2

    def value(delta):
        return (score(b * np.exp(x @ delta)) - score(b)) / mass

    eps = .0004
    step = np.eye(3) * eps
    gradient = [(value(v) - value(-v))/(2.*eps) for v in step]
    curvature = [[(value(a+b0) + value(-a-b0) - value(a-b0) - value(b0-a))/(4.*eps**2)
                  for a in step] for b0 in step]
    np.testing.assert_allclose(gradient, u / mass, atol=1.e-8, rtol=1.e-7)
    np.testing.assert_allclose(curvature, -h / mass, atol=1.e-8, rtol=1.e-7)
    coef = dict(enumerate(beta.T))
    output, _ = predict(pairs, block, b, x, coef)
    for q, e in output.items():
        np.testing.assert_allclose(score(e) - score(b), gains[q], rtol=1.e-11, atol=1.e-12)
        terms = e / (b * np.exp(x @ beta[:, q]))
        np.testing.assert_allclose(terms[i]*terms[j], terms[k]*terms[m], rtol=1.e-11, atol=0.)
    factors = rng.normal(size=(8, 4))[pairs].sum(axis=1)
    moved = statistics(pairs, block, y, b * np.exp(factors[:, 0]), x + factors[:, 1:], beta)
    for left, right in zip(moved, [n, mass, u, h, gains], strict=True):
        np.testing.assert_allclose(left, right, rtol=1.e-11, atol=1.e-12)
    forgotten = statistics(pairs[:3], block[:3], y[:3], b[:3], x[:3], beta)
    assert forgotten[:2] == (0, 0.)
    b[4] = y[4] = 0.
    masked = statistics(pairs, block, y, b, x)
    keep = b > 0.
    reduced = statistics(pairs[keep], block[keep], y[keep], b[keep], x[keep])
    for left, right in zip(masked[:4], reduced[:4], strict=True):
        np.testing.assert_allclose(left, right)


def optimization(rng):
    for _ in range(40):
        for p in [1, 2]:
            u = rng.normal(size=p)
            z = rng.normal(size=(3, p))
            h = z.T @ z / 3.
            for cap in LIMITS:
                result = solve(u, h, cap)
                def loss(v):
                    return .5 * (v @ h @ v + PENALTY*v.sum()**2) - u @ v
                independent = minimize(loss, np.zeros(p), method='SLSQP', bounds=[(0., cap)]*p,
                                       jac=lambda v: h @ v + PENALTY*v.sum() - u,
                                       constraints={'type': 'ineq', 'fun': lambda v: cap-v.sum()},
                                       options={'ftol': 1.e-13})
                assert independent.success
                np.testing.assert_allclose(loss(result), loss(independent.x), rtol=1.e-9, atol=1.e-11)
    stats = {k: (100, 1., rng.uniform(size=len(NAMES)), np.eye(len(NAMES)), None) for k in 'abc'}
    before = fit(stats, omit='b')[1]
    stats['b'] = (0, 0., None, None, None)
    after = fit(stats)[1]
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])
    zero = solve(np.zeros(2), np.zeros((2, 2)), 4.)
    np.testing.assert_array_equal(zero, 0.)


if __name__ == '__main__':
    rng = np.random.default_rng(621451)
    enumeration(rng)
    for _ in range(16):
        objective(rng)
    optimization(rng)
    print('Verified 33 enumerations, 16 derivatives and odds checks, 160 optimization problems and gene omissions.')
