"""Recover the site factors for the three fitted CSUBST references."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from csubst import cli, empirical_urn as urn, endpoint_io, omega, output_stat, param, parser_misc, runtime, substitution

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ancestral_neighborhood'))
from prepare import KEY, urn_profiles  # noqa: E402
from calibration import parent_distance  # noqa: E402
from evaluate import arguments  # noqa: E402

BASE = output_stat.BASE_OUTPUT_STATS
DEST = ('any2any', 'any2spe')


def context(root):
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', root / 'tree.nwk', report)
    i = args.index('--asrv')
    del args[i:i+2]
    args[args.index('urn')] = 'codon_model'
    args[args.index('any2spe')] = ','.join(output_stat.ALL_OUTPUT_STATS)
    args[args.index('--random_seed')+1] = (root / 'complete').read_text().split()[1]
    options = cli._build_parser().parse_args([*args, '--max_arity', '6'])
    g = param.get_global_parameters(options)
    g = runtime.ensure_output_layout(g, create_dir=True)
    g = parser_misc.prepare_input_context(g, include_foreground=True, include_marginal=True,
                                          resolve_state_subset=True, prepare_state=True)
    endpoint_io.prepare(g)
    n, s = (g['_endpoint_tensors'][k] for k in 'NS')
    empirical = dict(g, expectation_method='urn', asrv='empirical_all')
    data, rates = urn.fit_all_branches(empirical, n, s)
    pairs = pd.read_table(root / 'counts.tsv')
    a, b = pairs[KEY].to_numpy().T
    usable = np.isin(pairs[KEY], empirical['_asrv_training_ids']).all(axis=1)
    pairs = pairs[usable & (data.parents[a] != data.parents[b])].sort_values(KEY).reset_index(drop=True)
    if not len(pairs) or pairs.duplicated(KEY).any() or not (pairs.branch_id_1 < pairs.branch_id_2).all():
        raise ValueError('Invalid pair ledger.')
    return g, empirical, data, rates, pairs


def each_context(g):
    cfg = dict(g, expectation_method='urn', asrv='each')
    n, s = (cfg['_endpoint_tensors'][k] for k in 'NS')
    for channel, tensor in [('N', n), ('S', s)]:
        for suffix, counts in zip(['gad', 'ga', 'gd'], substitution.get_group_state_totals(tensor), strict=True):
            cfg[channel + '_ind_nomissing_' + suffix] = np.where(counts != 0.)
    return substitution.get_sub_sites(cfg, np.empty(s.shape[1]), np.empty(n.shape[1]), g['state_cdn'], s, n)


def each_profiles(cfg, channel, stat):
    tensor = cfg['_endpoint_tensors'][channel]
    bg, sg, cells, col, _ = omega._prepare_substitution_permutation_components(tensor, stat, channel, cfg)
    values = np.zeros((tensor.shape[0], len(cells), tensor.shape[1]))
    for i, group, a, d in cells:
        if a == d:
            continue
        weights = omega._resolve_sub_sites(cfg, sg, stat, group, a, d, col)
        draws = substitution.get_sub_branches(bg, stat, group, a, d)
        values[:, i] = omega.wallenius_inclusion_profiles(weights, draws, cfg)
    return values


def empirical_profiles(cfg, data, rates, channel):
    ids = cfg['_asrv_training_ids']
    if channel == 'N':
        p = urn_profiles(cfg, data, ids, rates.n_rate).transpose(0, 2, 1)
        return {'any2spe': p, 'any2any': p.sum(axis=1, keepdims=True)}
    pooled, destinations = [], []
    for j, group in enumerate(data.groups):
        if len(group) < 2:
            continue
        parent = cfg['state_cdn'][data.parents[ids]][:, :, group]
        weights = (parent @ (1. - np.eye(len(group)))) * (rates.s_rate * data.eligible[ids])[:, :, None]
        p = np.zeros((len(data.parents), len(group), len(rates.s_rate)))
        for i in range(len(group)):
            p[ids, i] = omega.wallenius_inclusion_profiles(weights[:, :, i], rates.s_draw_totals[ids, j, i], cfg)
        destinations.append(p)
        pooled.append(p.sum(axis=1))
    return {'any2spe': np.concatenate(destinations, axis=1), 'any2any': np.stack(pooled, axis=1)}


def profiles(g, empirical, data, rates, each):
    for channel in 'NS':
        tensor = g['_endpoint_tensors'][channel]
        for stat in BASE:
            yield 'observed', channel, stat, tensor.project(stat)
            yield 'codon', channel, stat, g['_endpoint_reducers'][channel]['projections'][stat]
            if each is not None:
                yield 'each', channel, stat, each_profiles(each, channel, stat)
        for stat, p in empirical_profiles(empirical, data, rates, channel).items():
            yield 'empirical_all', channel, stat, p


def dense(profile, sites):
    if not isinstance(profile, np.ndarray):
        profile = profile.toarray().reshape(profile.shape[0], -1, sites)
    if profile.shape[-1] != sites or (profile < 0.).any() or not np.isfinite(profile).all():
        raise ValueError('Invalid projected counts.')
    active = np.any(profile, axis=(0, 2))
    return np.ascontiguousarray(profile[:, active] if not active.all() else profile)


def overlap(p, ids):
    """Sum matching products within each site, retaining all posterior mass."""
    n, k = ids.shape
    out = np.empty((n, p.shape[-1]))
    if p.shape[1] * p.shape[2] >= 12000:
        spec = ','.join(['fs'] * min(3, k)) + '->s'
        for i, row in enumerate(ids):
            head = p[row[0]]
            if k > 3:
                head = head.copy()
                for j in row[1:-2]:
                    head *= p[j]
            np.einsum(spec, head, *[p[j] for j in row[max(1, k-2):]], out=out[i])
        return out
    batch = max(1, 1_000_000 // max(1, p.shape[1] * p.shape[2]))
    for i in range(0, n, batch):
        block = ids[i:i+batch].T
        v = p[block[0]]
        for col in block[1:-1]:
            v *= p[col]
        np.einsum('bfs,bfs->bs', v, p[block[-1]], out=out[i:i+batch])
    return out


def ledger(pairs, parent):
    ids = pairs[KEY].to_numpy()
    tv, valid = parent_distance(parent, ids)
    index = np.full((len(parent), len(parent)), -1, dtype=int)
    a, b = ids.T
    index[a, b] = index[b, a] = np.arange(len(ids))
    return index, tv, valid, pairs.dist_bl.to_numpy()


def choose(index, k, limit, seed):
    """Uniform subsets of cliques in the compatibility graph, without score cutoffs."""
    ids = np.flatnonzero((index >= 0).sum(axis=1) >= k-1)
    if k == 2:
        return np.argwhere(np.triu(index >= 0, k=1))
    if k == 3 or (k == 4 and limit == 0):
        triples = np.array([(a, b, c) for a, b in np.argwhere(np.triu(index >= 0, k=1))
                            for c in np.flatnonzero((index[a, b+1:] >= 0) & (index[b, b+1:] >= 0)) + b+1],
                           dtype=int).reshape(-1, 3)
        if k == 4:
            blocks = []
            for start in range(0, len(triples), 1024):
                part = triples[start:start + 1024]
                i, d = np.nonzero((index[part] >= 0).all(axis=1) & (np.arange(len(index)) > part[:, 2:]))
                blocks.append(np.column_stack((part[i], d)))
            return np.concatenate(blocks)
        if limit and len(triples) > limit:
            take = np.random.default_rng(seed).choice(len(triples), size=limit, replace=False)
            return triples[np.sort(take)]
        return triples
    if limit <= 0 or len(ids) < k:
        raise ValueError('Too few branches or invalid sample size (K>4 requires sampling).')
    rng = np.random.default_rng(seed)
    unique = {}
    for _ in range(200):
        x = np.sort(rng.choice(ids, size=(max(limit, 4096), k)), axis=1)
        good = np.ones(len(x), dtype=bool)
        for i, j in combinations(range(k), 2):
            good &= index[x[:, i], x[:, j]] >= 0
        unique.update(dict.fromkeys(map(tuple, x[good])))
        if len(unique) >= limit:
            return np.array(sorted(list(unique)[:limit]))
    raise ValueError('Too few compatible sets, reduce the requested sample size.')


def distances(combos, graph):
    index, tv, valid, dist = graph
    total = np.zeros((len(combos), tv.shape[1]))
    common = np.ones_like(total, dtype=bool)
    path = np.zeros(len(total))
    for i, j in combinations(range(combos.shape[1]), 2):
        rows = index[combos[:, i], combos[:, j]]
        if (rows < 0).any():
            raise ValueError('Ineligible combination.')
        total += tv[rows]
        common &= valid[rows]
        np.maximum(path, dist[rows], out=path)
    k = combos.shape[1]
    total /= k * (k-1) // 2
    total[~common] = 0.
    size = common.sum(axis=1, keepdims=True) - common
    x = np.divide(total.sum(axis=1, keepdims=True) - total, size, out=np.full_like(total, -1.),
                  where=common & (size > 0))
    return x, path
