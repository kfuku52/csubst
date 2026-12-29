"""Site-supported hit tables and a paired maximum-arity clade test."""
import hashlib
import json
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from csubst import (__version__, ete, foreground, omega, output_safety, param, randomness,
                    resource_cache, runtime, scan_permutation, site_index, substitution,
                    table, tree, tsv)

_BATCH = 1024
_CHECKPOINT_INTERVAL = 65536
_DRAWS = 32
_COUNTS = ['OCNany2spe', 'cutoff_OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe', 'omegaCany2spe']


class _Draw(NamedTuple):
    stems: tuple
    targets: tuple
    key: tuple = ()
    source: int | None = None


def _configurations(g, trait, start=0, history=None):
    """Expand descendants only for assignments requiring a new search."""
    if trait is None:
        branches = tuple(int(ete.get_prop(n, 'numerical_label')) for n in g['tree'].traverse()
                         if not ete.is_root(n))
        yield _Draw((), (branches, ()))
        return
    pool = tuple(map(int, g['target_ids'][trait]))
    excluded = [tuple(map(int, group)) for group in g['fg_dep_ids'][trait]]
    if g['site_index_mode'] == 'hits':
        yield _Draw((), (pool, excluded))
        return
    # The generator owns a single trait's clade index until its last draw.
    cache = foreground._build_trait_clade_permutation_cache(g, trait)
    stems = np.flatnonzero(cache['is_fg_stem'])
    bids = cache['branch_ids']
    if not g['fg_clade_permutation']:
        yield _Draw(tuple(bids[stems].tolist()), (pool, excluded))
        return

    # Condition on the component counts in each size bin, including components
    # belonging to the same named lineage. Include the observation in the null.
    owners = {bid: i for i, group in enumerate(excluded) for bid in group}
    groups = {}
    for i in stems.tolist():
        label = owners.get(int(bids[i]), len(excluded) + i)
        groups.setdefault(label, []).append(i)
    bins, _ = foreground._build_clade_permutation_bins_from_arrays(
        cache['size'], cache['is_fg_stem'], g['min_clade_bin_count'], sample_original_foreground=True)
    plan = scan_permutation.build_plan(np.digitize(cache['size'], bins[::-1]),
                                       np.ones(len(bids), dtype=bool), list(groups.values()),
                                       cache['descendant_indices_by_index'])

    def expand(config):
        # The sampler guarantees disjoint clades. DrawBlock uses only
        # membership, so no concatenated array, sort or deduplication is needed.
        if g['fg_stem_only']:
            parts = [tuple(int(bids[i]) for i in group) for group in config]
        else:
            descendants = cache['descendant_branch_ids_by_index']
            parts = [tuple(b for i in group for b in descendants[i].tolist()) for group in config]
        targets = tuple(b for part in parts for b in part)
        return targets, [part for part in parts if len(part) > 1 and g['fg_exclude_wg']]

    observed, observed_exclusions = expand(plan.observed)
    expected = {frozenset(pool).intersection(group) for group in excluded}
    if set(observed) != set(pool) or {frozenset(p) for p in observed_exclusions} != {p for p in expected if len(p) > 1}:
        raise ValueError('Foreground cannot be reproduced by non-overlapping clade assignments.')

    def interval(i):
        return int(cache['clade_starts'][i]), int(cache['clade_stops'][i])

    def key(config):
        # The same stems partitioned into different lineages can have
        # different within-group exclusions. Only ignore their ordering.
        return tuple(sorted(tuple(sorted(map(interval, group))) for group in config))

    if not start:
        yield _Draw(tuple(bids[stems].tolist()), (pool, excluded), key(plan.observed))
    for draw in range(max(1, start), g['fg_clade_permutation'] + 1):
        rng = randomness.generator(g['random_seed'], 'max_k', trait, draw)
        try:
            config, _ = scan_permutation.sample_configuration(plan, rng)
        except scan_permutation.SamplingError as exc:
            raise ValueError(f'No valid clade assignment for {trait}, draw {draw}.') from exc
        stem_ids = tuple(int(bids[i]) for group in config for i in group)
        clades = key(config)
        source = _reuse_draw(history, clades, cache, g['fg_stem_only']) if history else None
        yield _Draw(stem_ids, expand(config) if source is None else ((), ()), clades, source)


def _covers(broad, narrow):
    # Clades are disjoint preorder intervals. Component-wise containment
    # within matched lineages preserves eligibility at *every* K.
    if len(broad) != len(narrow):
        return False
    for outer, inner in zip(broad, narrow):
        if len(outer) != len(inner):
            return False
        for (lo, hi), (start, stop) in zip(outer, inner):
            if start < lo or stop > hi:
                return False
    return True


def _reuse_draw(history, key, cache, stem_only):
    """Return the index of a completed draw proving the same maximum or miss."""
    if key in history:
        return history[key][0]
    if stem_only:
        return None

    def contains(bid):
        pos = cache['clade_starts'][cache['branch_id_to_index'][bid]]
        return any(lo <= pos < hi for group in key for lo, hi in group)

    # Most assignments are disjoint. Reject those on the first interval
    # before comparing all components. A miss remains a miss. A winner,
    # including its tie-break, must still be in the smaller assignment.
    first = key[0][0][0]
    for broad, (source, winner) in history.items():
        lo, hi = broad[0][0]
        if lo <= first < hi and _covers(broad, key) and all(map(contains, winner)):
            return source
    return None


def _remember(history, items, rows):
    # Store only clade intervals, a row index and the winning branch IDs.
    # Bound both the containment scan and the number of retained components.
    limit = min(256, 8192 // len(items[0].stems))
    for offset, item in enumerate(items, start=len(rows) - len(items)):
        row = rows[offset]
        winner = tuple(map(int, row['branches'].split(','))) if row['arity'] else ()
        history[item.key] = offset, winner
        if len(history) > limit:
            del history[next(iter(history))]


def _score(g, syn, nonsyn, batch, k, minimum):
    """Only the selection step uses thresholded PP. Score raw counts as in expansion."""
    ids = np.asarray([branches for branches, _ in batch], dtype=np.int64)
    # With raw rates OCS below float_tol implies dS=0. A finite, strictly
    # positive omega cannot result. Hits mode can report infinity, so it
    # must not use this screen. Reuse only an existing CSR projection.
    if (k >= 4 and len(ids) >= 128 and g['site_index_mode'] == 'max_k'
            and any(name == 'omegaCany2spe' and value > 0
                    for name, value in table.parse_cutoff_stat(g['cutoff_stat']))):
        projection = getattr(syn, 'projections', {}).get('any2spe')
        if projection is not None and projection.dtype == np.float64 and projection.format == 'csr':
            from csubst.synonymous_bound import FoldedOCS
            if '_site_index_bound' not in g:
                g['_site_index_bound'] = FoldedOCS(projection)
            ids = ids[g['_site_index_bound'].could_pass(ids, g['float_tol'])]
            if not len(ids):
                return pd.DataFrame()
    g['current_arity'] = k
    param.initialize_df_cb_stats(g)
    obs_n = substitution.get_cb(ids, nonsyn, g, 'OCN', selected_base_stats=['any2spe'])
    obs_n = obs_n.loc[obs_n['cutoff_OCNany2spe'] >= minimum]
    if obs_n.empty:
        return obs_n
    cols = [f'branch_id_{j + 1}' for j in range(k)]
    obs_s = substitution.get_cb(obs_n[cols].to_numpy(dtype=np.int64), syn, g, 'OCS',
                                selected_base_stats=['any2spe'])
    cb = table.merge_tables(obs_s, obs_n)
    cb = substitution.add_dif_stats(cb, g['float_tol'], prefix='OC', output_stats=g['output_stats'])
    cb, _ = omega.calc_omega(cb, syn, nonsyn, g)
    return cb.loc[table.get_cutoff_stat_bool_array(cb, g['cutoff_stat'])].copy()


def _signature(g):
    # Only resumable runs pay for input digests. Include resolved IQ-TREE files
    # and normalized options, excluding process-specific callables and log paths.
    options = {k: v for k, v in g.config.items() if not callable(v) and k not in ('log_file', 'outdir')}
    # Use the bytes consumed by annotation even if the path has since changed.
    files = dict(g.get('_site_index_tree_digests', {}))
    for name in ('alignment_file', 'full_cds_alignment_file', 'nonsyn_recode_training_alignment',
                 'foreground', 'rooted_tree_file', 'iqtree_treefile',
                 'iqtree_state', 'iqtree_iqtree', 'iqtree_rate', 'iqtree_log'):
        if name in files:
            continue
        path = g.get(name)
        if name.startswith('iqtree_') and path == 'infer':
            path = g.get('path_' + name)
        if path and Path(path).is_file():
            if name in ('rooted_tree_file', 'iqtree_treefile'):
                files[name] = hashlib.sha256(tree.read_newick_bytes(path, option='--' + name)).hexdigest()
            else:
                files[name] = resource_cache.sha256_file(path)
    data = [__version__, np.__version__, options, files, g.get('_endpoint_input_fingerprint')]
    return hashlib.sha256(json.dumps(data, default=str, sort_keys=True).encode()).hexdigest()


def _digest(signature, state):
    return hashlib.sha256((signature + json.dumps(state, sort_keys=True)).encode()).hexdigest()


class _Checkpoint:
    """Only the unscored suffix and current winners are needed after a restart."""

    def __init__(self, g):
        self.path = None
        self.state = dict(rows=[], k=None, after=[], best=[])
        if not g['site_index_resume']:
            return
        self.path = Path(runtime.output_path(g, 'site_index.json'))
        output_safety.validate_destination(self.path)
        if self.path.is_symlink():
            raise ValueError('Site index checkpoint cannot be a symbolic link.')
        self.signature = _signature(g)
        if self.path.exists():
            try:
                record = json.loads(self.path.read_text(encoding='utf-8'))
            except (ValueError, RecursionError) as exc:
                raise ValueError('Invalid site index checkpoint.') from exc
            if (not isinstance(record, dict) or record.get('signature') != self.signature or
                    record.get('digest') != _digest(self.signature, record.get('state'))):
                raise ValueError('Site index checkpoint is damaged or belongs to different inputs or options.')
            self.state = record['state']
            print('Resuming site index after {} configurations, K = {}.'.format(
                len(self.state['rows']), self.state['k']), flush=True)
        if g.get('expectation_method') == 'urn':
            # A completed block need never be scored again. Carry its method
            # labels forward even when resuming directly at the final output.
            methods = g.setdefault('_urn_expectation_methods', {})
            methods.update(self.state.get('wallenius_methods', {}))
            self.state['wallenius_methods'] = methods

    def save(self):
        if self.path is not None:
            record = dict(signature=self.signature, state=self.state, digest=_digest(self.signature, self.state))
            resource_cache.atomic_write_text(self.path, json.dumps(record, separators=(',', ':')) + '\n')


def _update(best, cb, batch, k):
    """Visit each combination once, regardless of how many draws share it."""
    if cb.empty:
        return
    masks = dict(batch)
    cols = [f'branch_id_{i + 1}' for i in range(k)]
    for row in cb[cols + _COUNTS].itertuples(index=False, name=None):
        branches = tuple(row[:k])
        score = row[-1]
        if not np.isfinite(score):
            continue
        mask = masks[branches]
        while mask:
            bit = mask & -mask
            mask ^= bit
            i = bit.bit_length() - 1
            prev = best[i]
            if (prev is None or score > prev['omegaCany2spe'] or
                    (score == prev['omegaCany2spe'] and branches < tuple(prev['branches']))):
                best[i] = dict(zip(_COUNTS, row[k:]), branches=list(branches), arity=k)


def _summary(rows):
    obs, *null = rows
    # A miss ranks below every hit. It is still a draw in the test denominator.
    def rank(row):
        return row['arity'], row.get('omegaCany2spe', 0.)
    # The same branches under the same fit are a tie, including when
    # replaying checkpoints written with batch-dependent rounding.
    exceedances = sum(r['branches'] == obs['branches'] or rank(r) >= rank(obs) for r in null)
    return dict(obs, mode='max_k', num_permutations=len(null), null_as_extreme=exceedances,
                p_max_k=(1 + exceedances) / (1 + len(null)) if null else np.nan)


def _max_block(g, syn, nonsyn, block, configurations, checkpoint, trait, first, minimum):
    state = checkpoint.state
    sources = state.get('reuse', [None] * len(configurations))
    best = state['best'] or [None] * len(configurations)
    cap = max((plan[2] for plan in block.plans), default=1) if block is not None else 1
    for k in range(state['k'] or cap, 1, -1):
        pending = sum(1 << i for i, row in enumerate(best)
                      if sources[i] is None and (row is None or row['arity'] == k))
        if not pending:
            break
        stream = block.candidates(k, pending, tuple(state['after']))
        count = 0
        while batch := list(islice(stream, _BATCH)):
            _update(best, _score(g, syn, nonsyn, batch, k, minimum), batch, k)
            count += len(batch)
            if count % _CHECKPOINT_INTERVAL == 0:
                state.update(k=k, after=list(batch[-1][0]), best=best)
                checkpoint.save()
        print(f'Site index {trait}, first draw {first}, K={k}, candidates={count}', flush=True)
        state.update(k=k - 1, after=[], best=best)
        if count:
            checkpoint.save()
    for i, item in enumerate(configurations):
        if sources[i] is not None:
            result = state['rows'][sources[i]]
        else:
            hit = best[i] or dict(arity=0, branches=[])
            result = dict(hit, branches=','.join(map(str, hit['branches'])))
        state['rows'].append(dict(result, trait=trait, draw=first + i, stems=','.join(map(str, item.stems))))
    state.pop('reuse', None)
    state.update(k=None, after=[], best=[])
    checkpoint.save()


def _hits(g, syn, nonsyn, block, trait, minimum, written):
    for k in range(2, g['max_arity'] + 1):
        count = hits = 0
        stream = block.candidates(k, 1)
        while batch := list(islice(stream, _BATCH)):
            count += len(batch)
            cb = _score(g, syn, nonsyn, batch, k, minimum)
            if cb.empty:
                continue
            if g['branch_dist']:
                cb = tree.get_node_distance(tree=g['tree'], cb=cb, ncpu=g['threads'], float_type=g['float_type'])
            cb = substitution.get_substitutions_per_branch(cb, g['branch_table'], g)
            cb.insert(0, 'trait', trait)
            tsv.write_dataframe(cb, runtime.output_path(g, f'cb_{k}.tsv'), report_context=g,
                                float_format=g['float_format'], header=k not in written,
                                mode='a' if k in written else 'w')
            written.add(k)
            hits += len(cb)
        yield dict(trait=trait, arity=k, mode='site_index', num_candidates=count, num_qualified=hits)
        if not count:
            break


def run(g, syn, nonsyn):
    """Keep the projection and the null fit shared across traits and arities."""
    checkpoint = _Checkpoint(g)
    names = list(g['target_ids']) if g['foreground'] else [None]
    indexed = substitution.get_reducer_sub_tensor(nonsyn, g, label='cb_OCN')
    projection = substitution._get_sparse_cb_projection(indexed, 'any2spe')
    if g['foreground'] and not g['fg_clade_permutation']:
        branches = {int(bid) for name in names for bid in g['target_ids'][name]}
    else:
        branches = range(projection.shape[0])
    index = site_index.build_index(projection, indexed.num_site, branches, g['min_ocn_site_pp'], g['max_arity'])
    deps = [set() for _ in range(projection.shape[0])]
    for i, group in enumerate(g['dep_ids']):
        for b in group:
            deps[int(b)].add(i)
    minimum = table.expansion_ocn_bound(table.parse_cutoff_stat(g['cutoff_stat']), 'ocn_bound')
    summaries = []
    written = set()
    rows = checkpoint.state['rows']
    size = 1 + g['fg_clade_permutation']
    for ordinal, name in enumerate(names):
        trait = ('foreground' if name == 'PLACEHOLDER' else name) if name is not None else 'all'
        if g['site_index_mode'] == 'hits':
            pool = next(_configurations(g, name)).targets
            block = site_index.DrawBlock(index, [pool], deps, g['max_arity'])
            summaries.extend(_hits(g, syn, nonsyn, block, trait, minimum, written))
            del block
            continue
        start = ordinal * size
        # Each draw has a separate random stream. Skip completed blocks
        # directly, including their clade sampling and descendant expansion.
        completed = len(rows) - start
        history = {}
        configs = _configurations(g, name, start=completed, history=history)
        for first in range(completed, size, _DRAWS):
            items = list(islice(configs, _DRAWS))
            # Preserve mask positions and the exact candidate stream on a
            # mid-block restart, including checkpoints predating reuse.
            if any(item.source is not None for item in items):
                checkpoint.state['reuse'] = [item.source for item in items]
            sources = checkpoint.state.get('reuse', [None] * len(items))
            draws = [item.targets if source is None else ((), ()) for item, source in zip(items, sources)]
            block = site_index.DrawBlock(index, draws, deps, g['max_arity']) if None in sources else None
            _max_block(g, syn, nonsyn, block, items, checkpoint, trait, first, minimum)
            del block
            if first + len(items) < size:
                _remember(history, items, rows)
        summaries.append(_summary(rows[start:start + size]))
    if rows:
        columns = ['trait', 'draw', 'stems', 'arity', 'branches', *_COUNTS]
        tsv.write_dataframe(pd.DataFrame(rows, columns=columns), runtime.output_path(g, 'cb_max_k.tsv'),
                            report_context=g, float_format=g['float_format'])
    stats = pd.DataFrame(summaries)
    if rows:
        stats = stats.reindex(columns=columns + ['mode', 'num_permutations', 'null_as_extreme', 'p_max_k'])
    stats['cutoff_stat'] = g['cutoff_stat']
    stats['min_ocn_site_pp'] = g['min_ocn_site_pp']
    return stats
