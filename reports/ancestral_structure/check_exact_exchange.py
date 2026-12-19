"""Check profiled fits against direct enumeration and independent constrained maximization."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_expit

from check_exchanges import brute
from exact_exchange import LIMITS, PENALTY, optimum, panel_gradient, records
from scale_exchange import CASES, transformed


def example(rng, theta, size):
    pairs = np.array(list(combinations(range(size), 2)))
    group = np.zeros(len(pairs))
    x = rng.normal(size=(len(pairs), 2)) / 3.
    b = rng.uniform(.1, 1., size=len(pairs))
    y = b * np.exp(x @ theta + rng.normal(size=len(pairs)) / 3.)
    y[0] = b[0] = 0.
    y[1] = 0.
    n, mass, block = records(pairs, group, y, b, x)
    i, j, k, m = np.asarray(list(brute(pairs))).T
    keep = b[i] * b[j] * b[k] * b[m] > 0.
    assert n == keep.sum()
    w1, w2 = (y[i] * y[j])[keep], (y[k] * y[m])[keep]
    np.testing.assert_allclose((w1 + w2).sum(), mass)

    def score(beta):
        e = b * np.exp(x @ beta)
        ratio = (e[i] * e[j])[keep] / (e[k] * e[m])[keep]
        return (w1 @ log_expit(np.log(ratio)) + w2 @ log_expit(-np.log(ratio))) / mass

    return block, score


def check(rng, theta, scale, penalty):
    entries = [example(rng, theta, n) for n in [6, 7, 8]]
    base = panel_gradient({k: v[0] for k, v in enumerate(entries)}, penalty=0.)
    gradient = transformed(base, scale, penalty)
    for omit in [None, 0, 1, 2]:
        def loss(beta):
            scores = [f(beta * [1., scale]) for i, (_, f) in enumerate(entries) if i != omit]
            return penalty * beta.sum()**2 / 2. - np.mean(scores)

        at = rng.random(2)
        eps = 1.e-5
        diff = [(loss(at - v) - loss(at + v)) / (2. * eps) for v in np.eye(2) * eps]
        np.testing.assert_allclose(gradient(*at, omit), diff, rtol=1.e-7, atol=1.e-10)
        for limit in LIMITS:
            answer = optimum(gradient, omit, limit)
            beta = np.array([answer['G'], answer['C']])
            result = minimize(loss, np.full(2, limit / 4.), method='SLSQP',
                              bounds=[(0., limit)] * 2, options={'ftol': 1.e-13},
                              constraints={'type': 'ineq', 'fun': lambda v: limit - v.sum()})
            if not result.success:
                raise ValueError(result.message)
            np.testing.assert_allclose(loss(beta), result.fun, rtol=0., atol=1.e-11)
            np.testing.assert_allclose(beta, result.x, rtol=0., atol=1.e-5)
            assert (answer['feasible_C'] > 0.) == (answer['C'] > 0.)


def main():
    settings = [[-1., -2.], [3., -2.], [-1., 4.], [1., .8], [4., 4.]]
    for scaled, penalty in [(False, PENALTY), *CASES.values()]:
        rng = np.random.default_rng(143950)
        for theta in settings:
            for _ in range(4):
                check(rng, theta, 2.5 if scaled else 1., penalty)
    graph = np.array(list(combinations(range(4), 2)))
    assert records(graph, np.zeros(6), np.zeros(6), np.ones(6), np.ones((6, 2))) == (3, 0., None)
    print('320 finite-difference gradients and 640 exact fits verified including gene omissions.')


if __name__ == '__main__':
    main()
