"""Integrate pair matches and a bound conditional on both edges changing amino acid."""
from itertools import groupby

import numpy as np

from csubst.endpoint_pair import _EdgeEvidence, _edge_kernel

FIELDS = ('observed_n', 'observed_s', 'expected_n', 'expected_s', 'maximum_n')


def plan(model, pairs):
    """Index requested disjoint edges by the split at their most recent common ancestor."""
    count = len(model.parents)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('Use integer branch pairs.')
    if (pairs < 0).any() or (pairs >= count).any() or (pairs == model.root).any():
        raise ValueError('Invalid focal branch ID.')
    index = np.full((count, count), -1, dtype=int)
    a, b = pairs.T
    index[a, b] = index[b, a] = np.arange(len(pairs))
    selected = set(pairs.ravel())
    ids, splits = {}, {}
    seen = []
    for node in reversed(model.order):
        children = [c for c in model.children[node] if len(ids[c])]
        joins = []
        for j, left in enumerate(children[:-1]):
            for right in children[j+1:]:
                where = index[np.ix_(ids[left], ids[right])]
                li, ri = np.nonzero(where >= 0)
                if len(li):
                    number = where[li, ri]
                    joins.append((left, right, number, li, ri))
                    seen.extend(number)
        splits[node] = children, joins
        ids[node] = ([node] if node in selected else []) + [i for c in children for i in ids[c]]
    if sorted(seen) != list(range(len(pairs))):
        raise ValueError('Use distinct unordered pairs of edges on separate paths.')
    return splits, selected


def event_features(transition, membership, different, syn):
    return np.concatenate([(transition * different) @ membership, transition * syn], axis=-1)


def flatten(matrix, selection, channels):
    """By site and branch, concatenate category and ancestral state, retaining destination."""
    rates, width, states, size = matrix.shape
    values = matrix.reshape(rates, width, states, size // channels, channels)[..., selection]
    return np.ascontiguousarray(values.transpose(1, 3, 0, 2, 4)).reshape(width, size // channels,
                                                                         rates * states, -1)


def marginals(own, other_total):
    width, branches, states, labels = own.shape
    features = own.transpose(0, 1, 3, 2).reshape(width, branches * labels, states)
    product = features @ other_total.swapaxes(-1, -2)
    return product.reshape(width, branches, labels, other_total.shape[1]).swapaxes(-1, -2)


def cross(left, right, weights, slices, channels, li, ri):
    """Averaging over one latent class and state makes the two products dependent."""
    width = weights.shape[1]
    weight = weights.transpose(1, 0, 2).reshape(width, 1, -1, 1)
    values = np.empty((len(FIELDS), len(li), width))
    for j, section in enumerate(slices):
        x = flatten(left, section, channels)
        y = flatten(right, section, channels)
        x *= weight
        comparison = x.reshape(width, x.shape[1], -1) @ y.reshape(width, y.shape[1], -1).swapaxes(-1, -2)
        values[j] = comparison[:, li, ri].T
        if j == 2:
            # Both vectors are masses after requiring an N event on the opposite edge.
            a = marginals(x, y.sum(axis=-1))
            b = marginals(y, x.sum(axis=-1)).swapaxes(1, 2)
            maximum = np.minimum(a, b).sum(axis=-1)
            mass = a.sum(axis=-1)
            if (np.max(np.abs(mass - b.sum(axis=-1))) > 1.e-11 or
                    (comparison > maximum + 1.e-12).any() or (maximum > mass + 1.e-12).any()):
                raise ArithmeticError('Inconsistent double-event marginals or agreement bound.')
            values[4] = np.maximum(maximum, comparison)[:, li, ri].T
    return values


def joint_sites(model, tips, amino, pairs, *, eligible=None, missing=None, block_size=4):
    """Return pair by site matrices for observations, joint predictions and the N ceiling."""
    pairs = np.asarray(pairs)
    amino = np.asarray(amino)
    splits, selected = plan(model, pairs)
    sites = len(next(iter(tips.values())))
    if eligible is None:
        eligible = np.ones((len(model.parents), sites), dtype=bool)
    out = np.full((len(FIELDS), len(pairs), sites), np.nan)
    nr = len(model.rates)
    labels = int(amino.max()) + 1
    membership = np.eye(labels)[amino]
    different = amino[:, None] != amino
    syn = ~different & ~np.eye(len(amino), dtype=bool)
    k = labels + len(amino)
    sections = [slice(0, labels), slice(labels, k), slice(k, k + labels), slice(k + labels, 2*k)]
    branches = {c for children, _ in splits.values() for c in children}
    transitions = {i: np.stack([model.transition(i, j) for j in range(nr)]) for i in branches}
    raw = {i: event_features(transitions[i], membership, different, syn) for i in selected}
    records = model.iter_blocks(tips, block_size=block_size, branch_ids=branches, joint=False,
                                transform=_EdgeEvidence(nr), transform_rate_context=True, category_nodes=True,
                                tip_missing=missing)
    for start, block in groupby(records, key=lambda record: record.start):
        weights, kernels = {}, {}
        for record in block:
            child = record.child
            sl = slice(start, record.stop)
            if splits[child][1]:
                weights[child] = record.category_node
            if child in branches:
                evidence = np.stack([record.reduced[j] for j in range(nr)])
                kernels[child] = _edge_kernel(transitions[child], evidence)
        lifted = {}
        for node in reversed(model.order):
            children, joins = splits[node]
            if not children:
                continue
            messages = {}
            for child in children:
                kernel = kernels.pop(child)
                parts = []
                if child in selected:
                    observed = event_features(kernel, membership, different, syn)
                    expected = np.broadcast_to(raw[child][:, None], observed.shape)
                    direct = np.concatenate([observed, expected], axis=-1)
                    direct[:, ~eligible[child, sl]] = 0.
                    parts.append(direct)
                if child in lifted:
                    # Move all descendant features up one edge with the posterior kernel.
                    parts.append(kernel @ lifted.pop(child))
                messages[child] = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)
            for left, right, indices, li, ri in joins:
                out[:, indices, sl] = cross(messages[left], messages[right], weights[node], sections, 2*k, li, ri)
            if node != model.root:
                lifted[node] = (messages[children[0]] if len(children) == 1 else
                                np.concatenate(list(messages.values()), axis=-1))
    if not np.isfinite(out).all() or (out < 0).any() or (out > 1 + 1.e-10).any():
        raise ValueError('Invalid joint pair-site probability.')
    return dict(zip(FIELDS, out, strict=True))
