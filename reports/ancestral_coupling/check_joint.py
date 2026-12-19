"""Evaluate the two-node amino-acid posterior by enumerating every internal state."""
from itertools import product

import numpy as np
from scipy.linalg import expm

from csubst.endpoint import EndpointModel
from joint_context import equality


def enumerate_law(model, tips, membership, missing, ids):
    sites = len(next(iter(tips.values())))
    states = len(model.pi)
    total = np.zeros(sites)
    weighted = np.zeros((len(ids), len(ids), sites))
    for rate, weight in zip(model.rates, model.weights, strict=True):
        trans = [expm(model.q * d * rate) for d in model.lengths]
        for assignment in product(range(states), repeat=len(ids)):
            chosen = dict(zip(ids, assignment, strict=True))
            p = np.full(sites, weight * model.pi[chosen[model.root]])
            for node in model.order[1:]:
                row = trans[node][chosen[model.parents[node]]]
                if node in chosen:
                    p *= row[chosen[node]]
                else:
                    contribution = tips[node] @ row
                    contribution[missing[node]] = 1.
                    p *= contribution
            collapsed = membership[list(assignment)]
            weighted += (collapsed @ collapsed.T)[:, :, None] * p
            total += p
    return weighted / total


def checks():
    # A zero edge, nested clades, ambiguous observations, a completely
    # unobserved site, a polytomy and three rate categories including zero.
    parents = [4, 4, 5, 5, 7, 6, 7, -1, 6, 7]
    lengths = [.3, .4, .05, .7, .18, 0., .1, 0., .09, .3]
    q = np.array([[-1.1, .4, .7], [.4, -.6, .2], [.7, .2, -.9]])
    model = EndpointModel(parents, lengths, q, [1./3]*3, [0., .35, 2.], [.1, .6, .3])
    rng = np.random.default_rng(835)
    tips = {i: rng.random((7, 3)) for i in model.leaves}
    for i in tips:
        tips[i][:2] = np.eye(3)[[i % 3, 0]]
        tips[i][6] = 0.
    missing = {i: np.arange(7) == 6 for i in tips}
    missing[1][0] = True
    for membership in [np.eye(3), np.eye(2)[[0, 0, 1]]]:
        ids, exact = equality(model, tips, membership, missing, block_size=3)
        reference = enumerate_law(model, tips, membership, missing, ids)
        np.testing.assert_allclose(exact, reference, rtol=1.e-12, atol=1.e-14)
        np.testing.assert_array_equal(exact, exact.swapaxes(0, 1))
        np.testing.assert_allclose(exact[list(ids).index(5), list(ids).index(6)], 1., atol=1.e-14)
        _, single = equality(model, tips, membership, missing, block_size=1)
        np.testing.assert_allclose(single, exact, rtol=1.e-12, atol=1.e-14)
    print('Exact joint context agrees with exhaustive enumeration and both block sizes.')


if __name__ == '__main__':
    checks()
