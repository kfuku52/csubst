"""Exact agreement of ancestral amino acids under the fitted tree and site-rate mixture."""
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

from csubst import endpoint, endpoint_io, fitted_model
from csubst.endpoint_pair import _EdgeEvidence, _edge_kernel
from coupling import agreement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
from calibration import neighborhood_maps, parent_distance


def equality(model, tips, membership, missing=None, block_size=12):
    """Return internal node IDs and P(AA_i == AA_j | tips) for each pair and site.

    Given the rate class and state at the most recent common ancestor, the
    two child subtrees are independent. Propagate descendant state labels
    upward through the conditional kernels, then weight the cross product
    once by the common ancestor's joint class and state distribution.
    """
    internal = np.array([u for u in model.order if u not in model.leaves])
    index = {node: i for i, node in enumerate(internal)}
    count = len(model.rates)
    sites = len(next(iter(tips.values())))
    states, labels = membership.shape
    values = np.full((len(internal), len(internal), sites), np.nan)
    diagonal = np.arange(len(internal))
    values[diagonal, diagonal] = 1.
    selected = set(internal) - {model.root}
    matrices = {u: np.stack([model.transition(u, i) for i in range(count)]) for u in selected}
    records = model.iter_blocks(tips, block_size=block_size, branch_ids=selected, joint=False,
                                transform=_EdgeEvidence(count), transform_rate_context=True,
                                category_nodes=True, tip_missing=missing)
    for start, block in groupby(records, key=lambda row: row.start):
        weights, kernels = {}, {}
        for record in block:
            node = record.child
            if node in index:
                weights[node] = record.category_node
            if node in selected:
                evidence = np.stack([record.reduced[i] for i in range(count)])
                kernels[node] = _edge_kernel(matrices[node], evidence)
        width = weights[model.root].shape[1]
        sl = slice(start, start + width)
        identity = np.broadcast_to(membership, (count, width, states, labels))
        messages = {}
        for node in reversed(internal):
            groups = [(np.array([index[node]]), identity)]
            for child in model.children[node]:
                if child in messages:
                    ids, downstream = messages.pop(child)
                    groups.append((ids, kernels.pop(child) @ downstream))
            # Columns of each lifted message are indexed by descendant and label.
            flattened = []
            for ids, matrix in groups:
                arranged = matrix.reshape(count, width, states, len(ids), labels).transpose(1, 3, 0, 2, 4)
                flattened.append((ids, arranged.reshape(width, len(ids), -1)))
            for i, (left, matrix) in enumerate(flattened[:-1]):
                weighted = (matrix.reshape(width, len(left), count, states, labels) *
                            weights[node].transpose(1, 0, 2)[:, None, :, :, None]).reshape(matrix.shape)
                for right, other in flattened[i+1:]:
                    same = weighted @ other.swapaxes(-1, -2)
                    values[left[:, None], right, sl] = same.transpose(1, 2, 0)
                    values[right[:, None], left, sl] = same.transpose(2, 1, 0)
            if node != model.root:
                messages[node] = (np.concatenate([ids for ids, _ in groups]),
                                  np.concatenate([matrix for _, matrix in groups], axis=-1))
    if not np.isfinite(values).all() or (values < 0.).any() or (values > 1. + 1.e-10).any():
        raise ValueError('Invalid joint agreement.')
    return internal, np.minimum(values, 1.)


def conditional_agreement(g, data, pairs, edges, *, return_distance=False):
    state = g['state_cdn']
    parents, lengths = endpoint_io._tree_arrays(g, structural=False)
    rates, weights = endpoint_io.model_rates(g)
    pi = g.get('equilibrium_frequency', g.get('empirical_eq_freq'))
    model = endpoint.EndpointModel(parents, lengths, g['instantaneous_codon_rate_matrix'], pi, rates, weights)
    observed, _ = fitted_model.observation_masks(g['tree'], state)
    tips = {u: state[u] for u in model.leaves}
    missing = {u: ~observed[u] for u in model.leaves}
    membership = endpoint_io._mapping(g, 'AA', len(pi))
    ids, same = equality(model, tips, membership, missing)
    lookup = np.full(len(parents), -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    a, b = lookup[parents[pairs]].T
    if (a < 0).any() or (b < 0).any():
        raise ValueError('Only branches with internal parents are supported.')
    tv, valid = parent_distance(data.aa_parent[data.aa_rows], pairs)
    mismatch = np.where(valid, 1. - same[a, b], 0.)
    # The best coupling of the two marginals bounds the actual posterior agreement.
    if np.any(mismatch < tv - 1.e-9):
        raise ValueError('The tree posterior exceeds the marginal agreement bound.')
    print('Supported cells, mean mismatch TV/joint and maximum difference',
          valid.sum(), tv[valid].mean(), mismatch[valid].mean(), (mismatch - tv).max(), flush=True)
    common = valid.copy()
    x = {}
    for key, graph in neighborhood_maps(mismatch.shape[1], edges).items():
        count = (graph @ valid.T).T
        common &= count > 0
        x[key] = np.divide((graph @ mismatch.T).T, count, out=np.zeros_like(mismatch), where=count > 0)
    count = valid.sum(axis=1, keepdims=True) - valid
    common &= count > 0
    x['global'] = np.divide(mismatch.sum(axis=1, keepdims=True) - mismatch, count,
                            out=np.zeros_like(mismatch), where=count > 0)
    for values in x.values():
        values[~common] = -1.
    maps = agreement(x)
    return (maps, mismatch, valid) if return_distance else maps
