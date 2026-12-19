"""Fit and apply a branch-matched composite score for exchanging partners."""
import numpy as np
from scipy.special import expit

from branch_margins import Margins

NAMES = ['G', 'C', 'L', 'R', 'VA', 'VAP', 'VAS']
MODELS = {name: tuple(name) for name in ['C', 'G', 'GC', 'GL', 'GR', 'GG']}
MODELS.update({'G_' + k: ('G', k) for k in NAMES[4:]})
LIMITS = [4., 1.]
PENALTY = 1.e-4


def comparisons(pairs):
    """Two complete matchings of the same four vertices, once per unordered contrast."""
    _, ends = np.unique(pairs, return_inverse=True)
    left, right = ends.reshape(-1, 2).T
    if len(left) < 4:
        return
    size = int(ends.max()) + 1
    edges = np.full((size, size), -1, dtype=int)
    edges[left, right] = edges[right, left] = np.arange(len(left))
    if (left == right).any() or np.count_nonzero(edges >= 0) != 2 * len(left):
        raise ValueError('Expected a simple undirected graph.')
    # Bound peak memory in large, dense test sets.
    chunk = max(1, 200000 // len(left))
    for start in range(0, len(left), chunk):
        stop = min(len(left), start + chunk)
        i, j = np.nonzero(np.arange(start, stop)[:, None] < np.arange(len(left)))
        i += start
        a, b, c, d = left[i], right[i], left[j], right[j]
        ok = (a != c) & (a != d) & (b != c) & (b != d)
        for s, t in [(c, d), (d, c)]:
            k, m = edges[a, s], edges[b, t]
            # The alternative itself would be encountered later. Missing
            # edges have index -1 and cannot survive this comparison.
            use = ok & (i < k) & (i < m)
            if use.any():
                yield i[use], j[use], k[use], m[use]


def design(data, label):
    b = data[label]
    inputs = [data[label + '/' + k] for k in ['global', 'contact', 'sequence', 'shuffle', *NAMES[4:]]]
    if any(v.shape != b.shape or not np.isfinite(v).all() or (v < 0.).any()
           or not np.array_equal(v > 0., b > 0.) for v in [b, *inputs]):
        raise ValueError('Inconsistent pair expectations.')
    x = np.zeros((len(b), len(inputs)))
    keep = b > 0.
    for i, v in enumerate(inputs):
        ref = b if i < 4 else inputs[0]
        x[keep, i] = np.log(v[keep] / ref[keep])
    return b, x


def statistics(pairs, group, y, b, x, beta=None):
    """Return mass, score and curvature at zero, and optional exact changes from zero."""
    if (pairs.shape != (len(b), 2) or x.shape[0] != len(b) or group.shape != b.shape or y.shape != b.shape
            or not all(np.isfinite(v).all() for v in [x, b, y]) or (b < 0.).any() or (y < 0.).any()):
        raise ValueError('Incompatible exchange arrays.')
    if np.any((b == 0.) & (y > 0.)):
        raise ValueError('Observed N outside the expected support.')
    p = x.shape[1]
    mass, n, u, h = 0., 0, np.zeros(p), np.zeros((p, p))
    changes = None if beta is None else np.zeros(beta.shape[1])
    for fold in np.unique(group):
        ids = np.flatnonzero((group == fold) & (b > 0.))
        if not len(ids):
            continue
        info = np.column_stack([np.log(b[ids]), x[ids]])
        obs = y[ids]
        for i, j, k, m in comparisons(pairs[ids]):
            n += len(i)
            a, c = obs[i] * obs[j], obs[k] * obs[m]
            positive = (a + c) > 0.
            if not positive.any():
                continue
            a, c = a[positive], c[positive]
            crossed = info[i[positive]] + info[j[positive]] - info[k[positive]] - info[m[positive]]
            offset, z = crossed[:, 0], crossed[:, 1:]
            prob, complement = expit(offset), expit(-offset)
            mass += (a + c).sum()
            u += z.T @ (a * complement - c * prob)
            h += z.T @ (z * ((a + c) * prob * complement)[:, None])
            if beta is not None:
                shift = z @ beta
                # Stable difference in the log normalizer for either tail.
                old = np.logaddexp(0., offset)
                extra = np.logaddexp(0., offset[:, None] + shift) - old[:, None]
                changes += a @ shift - (a + c) @ extra
    return n, mass, u, h, changes


def solve(u, h, limit):
    """Solve the one- or two-parameter nonnegative quadratic on a closed simplex."""
    if len(u) not in [1, 2] or h.shape != (len(u), len(u)) or limit <= 0.:
        raise ValueError('Invalid exchange optimization problem.')
    q = (h + h.T) / 2. + PENALTY
    vertices = np.eye(len(u))
    candidates = [row * np.clip(u[i] / q[i, i], 0., limit) for i, row in enumerate(vertices)]
    if len(u) == 2:
        if np.linalg.det(q) > 0.:
            free = np.linalg.solve(q, u)
            if (free >= 0.).all() and free.sum() <= limit:
                candidates.append(free)
        origin, direction = limit * vertices[0], vertices[1] - vertices[0]
        curvature = direction @ q @ direction
        if curvature > 0.:
            step = direction @ (u - q @ origin) / curvature
            candidates.append(origin + direction * np.clip(step, 0., limit))
    best = max(candidates, key=lambda v: v @ u - .5 * (v @ q @ v))
    gradient = u - q @ best
    gap = limit * max(0., gradient.max()) - gradient @ best
    if not np.isfinite(gap) or gap > 1.e-11 or (best < 0.).any() or best.sum() > limit + 1.e-12:
        raise ArithmeticError('Invalid exchange solution.')
    return best


def fit(stats, omit=None):
    """Give every training gene with positive mass the same weight."""
    chosen = [key for key in sorted(stats) if key != omit and stats[key][1] > 0.]
    if not chosen or (omit is not None and omit not in stats):
        raise ValueError('No training weight or invalid omitted gene.')
    u, h = [np.mean([stats[k][i] / stats[k][1] for k in chosen], axis=0) for i in [2, 3]]
    coefficients = {}
    for limit in LIMITS:
        for name, columns in MODELS.items():
            use = [NAMES.index(k) for k in columns]
            point = solve(u[use], h[np.ix_(use, use)], limit)
            values = np.zeros(len(NAMES))
            np.add.at(values, use, point)
            coefficients[f'{int(limit)}_{name}'] = values
        np.testing.assert_allclose(coefficients[f'{int(limit)}_GG'], coefficients[f'{int(limit)}_G'],
                                   rtol=1.e-12, atol=1.e-14)
    return chosen, coefficients


def predict(pairs, group, b, x, coefficients):
    """Balance every proposal on the original raw reference within each clade pair."""
    names = list(coefficients)
    beta = np.stack([coefficients[k] for k in names])
    unique, index = np.unique(beta, axis=0, return_inverse=True)
    tilt = x @ unique.T
    result = np.empty_like(tilt)
    error = 0.
    for fold in np.unique(group):
        ids = np.flatnonzero(group == fold)
        task = Margins(pairs[ids], b[ids])
        for j in range(len(unique)):
            result[ids, j], residual, _ = task.balance(b[ids] * np.exp(tilt[ids, j]))
            error = max(error, residual)
    return {name: result[:, j] for name, j in zip(names, index.ravel(), strict=True)}, error
