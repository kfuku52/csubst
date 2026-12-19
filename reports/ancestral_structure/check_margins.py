"""Independent solutions and invariances for the branch-margin estimator."""
from itertools import combinations

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq

from branch_margins import Margins, project, redistribute


def cycle(rng):
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    b = rng.uniform(.1, 2., size=4)
    a = b * np.exp(rng.uniform(-2., 2., size=4))
    direction = np.array([1., -1., 1., -1.])

    def derivative(t):
        return np.log((b + direction*t) / a) @ direction

    root = brentq(derivative, -min(b[::2]) + 1.e-14, min(b[1::2]) - 1.e-14, xtol=1.e-15)
    result, scaled, _, _ = project(pairs, b, a)
    np.testing.assert_allclose(result, b + direction*root, atol=1.e-12, rtol=1.e-11)
    np.testing.assert_allclose(scaled.sum(), b.sum(), rtol=1.e-14)
    np.testing.assert_allclose(scaled / a, b.sum() / a.sum(), rtol=1.e-14)


def known(pairs, rng):
    """Construct an exact optimum first, then vary the feasible reference and the tilt."""
    m = np.eye(pairs.max() + 1)[pairs].sum(axis=1).T
    basis = null_space(m)
    truth = np.exp(rng.uniform(-3., 3., size=len(pairs)))
    b = truth.copy()
    if basis.shape[1]:
        change = basis @ rng.normal(size=basis.shape[1])
        b += change * (.8 / np.max(np.abs(change / truth)))
    a = truth * np.exp(m.T @ rng.uniform(-2., 2., size=len(m)))
    fitted, err, steps = Margins(pairs, b).balance(a)
    np.testing.assert_allclose(fitted, truth, atol=1.e-11, rtol=1.e-10)
    np.testing.assert_allclose(m @ fitted, m @ b, rtol=1.e-12, atol=0.)
    np.testing.assert_allclose(basis.T @ np.log(fitted / a), 0., atol=2.e-12)
    # Multiplying by arbitrary branch factors leaves the optimizer unchanged.
    perm = rng.permutation(len(pairs))
    moved = a * np.exp(m.T @ rng.normal(size=len(m)))
    new, _, _ = Margins(pairs[perm, ::-1], b[perm]).balance(moved[perm])
    np.testing.assert_allclose(new, truth[perm], atol=1.e-11, rtol=1.e-10)
    return err, steps


def sparse_complete():
    """Independent four-branch solution using products on opposite edges."""
    pairs = np.array(list(combinations(range(4), 2)))
    b = np.array([1., 1.e-4, 1.e-11, 1.e-12, 1.e-17, 1.e-13])
    a = b * np.array([1.094, .987, .925, .993, .969, .907])
    # Opposite edges must move by the same amount, with the three
    # increments summing to zero. Their product ratios must coincide.
    x, y = b[:3], b[:2:-1]

    def increments(ratio):
        product = ratio * a[:3] * a[:2:-1]
        return 2.*(product - x*y) / (x + y + np.sqrt((x-y)**2 + 4.*product))

    root = brentq(lambda ratio: increments(ratio).sum(), 0., 2., xtol=1.e-15)
    delta = increments(root)
    fitted, _, _ = Margins(pairs, b).balance(a)
    np.testing.assert_allclose(fitted, b + np.r_[delta, delta[::-1]], rtol=1.e-9, atol=0.)


def checks():
    sparse_complete()
    rng = np.random.default_rng(2214)
    for _ in range(100):
        cycle(rng)
    triangle = np.array([[0, 1], [0, 2], [2, 1]])
    square = np.array([[3, 5], [3, 6], [6, 4], [5, 4]])
    results = []
    for _ in range(50):
        all_edges = np.array(list(combinations(range(10), 2)))
        for graph in [triangle[:1], triangle, square, np.vstack([triangle, square]),
                      all_edges[rng.uniform(size=len(all_edges)) < .36], all_edges]:
            results.append(known(graph, rng))
    zero = np.zeros(len(square))
    np.testing.assert_array_equal(project(square, zero, zero)[0], zero)
    # Missing one edge makes the remaining graph a tree. The only feasible result is the reference.
    b = np.array([3., 0., 1., 4.]) * 1.e-208
    a = b * np.array([15., 3., .02, 1.])
    np.testing.assert_allclose(project(square, b, a)[0], b, rtol=1.e-11, atol=0.)
    pairs = np.vstack([square, square + 2])
    group = np.repeat([1, 4], 4)
    d = rng.uniform(.1, 2., size=8)
    global_n = d * rng.uniform(.1, 1., size=8)
    proposal = global_n * rng.uniform(.1, 2., size=8)
    for i in [1, 4]:
        use = group == i
        proposal[use] *= global_n[use].sum() / proposal[use].sum()
    inputs = {'raw': d, 'global': global_n, 'VAP': proposal}
    output, audit = redistribute(pairs, group, inputs)
    assert set(audit) == {'global_VAP', 'raw_global', 'raw_VAP'}
    for key, row in audit.items():
        anchor = key.split('_')[0]
        for i in [1, 4]:
            use = group == i
            m = np.eye(9)[pairs[use]].sum(axis=1).T
            np.testing.assert_allclose(m @ output[key][use], m @ inputs[anchor][use], rtol=1.e-12)
        assert row['folds'] == 2
        assert 0. < row['retained'] < row['proposed']
    changed = {k: v.copy() for k, v in inputs.items()}
    changed['raw'][4:] *= 10.
    after, _ = redistribute(pairs, group, changed)
    for key in output:
        np.testing.assert_array_equal(after[key][:4], output[key][:4])
    for graph, base, estimate in [(square, b, b + 1.), (square, b, a * np.nan), (square, -b, a),
                                  (square, b, a[:-1]), (square[:3], b, a), (square * 0, b, a),
                                  (np.vstack([triangle, triangle[0, ::-1]]), b, a)]:
        try:
            project(graph, base, estimate)
        except ValueError:
            continue
        raise AssertionError('Accepted invalid support or graph.')
    error, steps = np.max(results, axis=0)
    print('Verified 100 cycles and', len(results), 'known optima plus permuted equivalents.',
          'Largest relative residual', error, 'max steps', int(steps))


if __name__ == '__main__':
    checks()
