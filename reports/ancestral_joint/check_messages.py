"""Compare joint events and the pair-conditional ceiling with explicit state enumeration."""
import numpy as np
from scipy.linalg import expm

from csubst.endpoint import EndpointModel
from csubst.endpoint_pair import count_any2spe
from messages import FIELDS, joint_sites, plan


def fixture():
    p = [4, 4, 5, 5, 5, -1]
    lengths = [.11, .27, .42, 0., .38, 0.]
    q = np.array([[0., .1, .2, .7], [.1, 0., .4, .3], [.2, .4, 0., .7], [.7, .3, .7, 0.]])
    q -= np.diag(q.sum(axis=1))
    model = EndpointModel(p, lengths, q, [.25]*4, [0., .35, 2.], [.1, .6, .3])
    rng = np.random.default_rng(9388)
    tips = {i: rng.random((7, 4)) for i in model.leaves}
    for i, tip in tips.items():
        tip[:3] = np.eye(4)[[i % 4, 0, i % 2]]
        tip[-1] = 0.
    missing = {i: np.arange(7) == 6 for i in tips}
    missing[1][0] = True
    eligible = np.ones((6, 7), bool)
    eligible[:, -1] = False
    eligible[1, 0] = eligible[4, 3] = False
    pairs = np.array([[0, 1], [2, 0], [1, 2], [4, 2], [3, 4], [3, 0], [2, 3]])
    return model, tips, np.array([0, 0, 1, 2]), pairs, missing, eligible


def exhaustive(model, tips, amino, pairs, missing, eligible):
    width = eligible.shape[1]
    n = len(amino)
    values = np.indices((n,) * len(model.parents)).reshape(len(model.parents), -1)
    labels = np.eye(int(amino.max()) + 1)[amino]
    diff = amino[:, None] != amino
    syn = ~diff & ~np.eye(n, dtype=bool)
    denominator = np.zeros(width)
    result = np.zeros((len(FIELDS), len(pairs), width))
    joint = np.zeros((2, len(pairs), width, labels.shape[1]))
    for rate, prior in zip(model.rates, model.weights, strict=True):
        law = np.broadcast_to(prior * model.pi[values[model.root]], (width, values.shape[1])).copy()
        predicted = {}
        realized = {}
        for node in model.order[1:]:
            t = expm(model.q * rate * model.lengths[node])
            x, y = values[model.parents[node]], values[node]
            law *= t[x, y]
            if node in model.leaves:
                law *= np.where(missing[node][:, None], 1., tips[node][:, y])
            predicted[node] = (t[x] * diff[x]) @ labels, t[x] * syn[x]
            realized[node] = labels[y] * diff[x, y, None], np.eye(n)[y] * syn[x, y, None]
        denominator += law.sum(axis=1)
        for j, (a, b) in enumerate(pairs):
            for k, channel in enumerate([realized, predicted]):
                for idx in range(2):
                    p = (channel[a][idx] * channel[b][idx]).sum(axis=1)
                    result[2*k+idx, j] += law @ p
            u, v = predicted[a][0], predicted[b][0]
            joint[0, j] += law @ (u * v.sum(axis=1, keepdims=True))
            joint[1, j] += law @ (v * u.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(joint[0].sum(axis=-1), joint[1].sum(axis=-1), atol=1.e-14)
    result[4] = joint.min(axis=0).sum(axis=-1)
    result /= denominator
    result *= eligible[pairs].all(axis=1)
    return dict(zip(FIELDS, result, strict=True))


def check():
    model, tips, amino, pairs, missing, eligible = fixture()
    ref = exhaustive(model, tips, amino, pairs, missing, eligible)
    assert (ref['maximum_n'] > ref['expected_n'] + 1.e-4).any()
    assert ref['observed_s'].max() > 0 and ref['observed_n'].max() > 0
    for block, labels in [(1, amino), (3, amino), (12, np.array([2, 2, 1, 0]))]:
        result = joint_sites(model, tips, labels, pairs, missing=missing, eligible=eligible, block_size=block)
        for key in FIELDS:
            np.testing.assert_allclose(result[key], ref[key], rtol=1.e-11, atol=1.e-14, err_msg=key)
    other = joint_sites(model, tips, amino, pairs[::-1, ::-1], missing=missing, eligible=eligible)
    for key in FIELDS:
        np.testing.assert_allclose(other[key][::-1], ref[key], rtol=1.e-11, atol=1.e-14)
    production = count_any2spe(model, tips, amino, pairs, block_size=3, tip_missing=missing, eligible=eligible)
    direct = np.stack([ref[c].sum(axis=1) for c in FIELDS[:2]], axis=1)
    np.testing.assert_allclose(production, direct, rtol=1.e-11, atol=1.e-14)
    for invalid in ([[0, 4]], [[0, 1], [1, 0]], [[0, 0]], [[0, 5]], [[0, -1]]):
        try:
            plan(model, np.asarray(invalid))
        except ValueError:
            continue
        raise AssertionError(invalid)
    print('All five pair-site matrices agree with enumeration. Joint totals also agree with CSUBST.')


if __name__ == '__main__':
    check()
