"""Destination profiles for all-branch and cross-fitted codon urns."""

from collections import OrderedDict
from dataclasses import KW_ONLY, dataclass

import re
from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import minimize_scalar

from csubst import asrv, ete, omega


FOLD_COUNT = 4
ROUTE_PRIOR_COUNT = 0.5
SUPPORTED_STATS = frozenset(('any2any', 'any2spe'))


def parse_n_regions(value):
    intervals = []
    for token in value.split(','):
        match = re.fullmatch(r'([1-9][0-9]*)-([1-9][0-9]*)', token.strip())
        if not match:
            raise ValueError('--urn_n_regions expects comma-separated 1-based START-END intervals.')
        start, end = map(int, match.groups())
        if end < start:
            raise ValueError('--urn_n_regions interval ends before its start.')
        intervals.append((start, end))
    intervals.sort()
    if any(left[1] >= right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError('--urn_n_regions intervals overlap.')
    return intervals


def _regional_n_counts(g, counts):
    from csubst.parser_misc import get_site_index_alignment
    positions = get_site_index_alignment(g, counts.shape[1]) + 1
    labels = np.zeros(len(positions), dtype=int)
    for i, (start, end) in enumerate(parse_n_regions(g['urn_n_regions']), 1):
        if end > g.get('num_input_site', counts.shape[1]):
            raise ValueError('--urn_n_regions extends beyond the original codon alignment.')
        labels[(positions >= start) & (positions <= end)] = i
    groups = []
    for label in np.unique(labels):
        sites = np.flatnonzero(labels == label)
        groups.append((sites, counts[:, sites].sum(axis=1)))
    return groups


def fit_site_rates(counts, eligible):
    """Choose a mixture with the uniform profile by leave-one-branch-out scoring."""
    eligible = np.asarray(eligible, dtype=bool)
    return _fit_site_rates(counts, eligible, counts.sum(axis=0), eligible.sum(axis=0), eligible.sum(axis=1))


def _fit_site_rates(counts, eligible, site_counts, support, lengths):
    if len(counts) < 2 or not site_counts.any():
        return np.ones(counts.shape[1]), 1.
    # Correct for missing branch-sites in both the training profile and the
    # validation scores. With complete data all denominators are constant.
    # At an eligible cell the held-out branch always contributes exactly
    # one unit of support. Store the denominator once per site.
    reference = site_counts - counts
    np.maximum(reference, 0., out=reference)
    reference[~eligible] = 0.
    reference[:, support <= 1] = 0.
    reference /= np.maximum(support - 1, 1)
    total = reference.sum(axis=1, keepdims=True)
    uniform = 1. / np.maximum(lengths, 1)
    np.divide(reference, total, where=total > 0, out=reference)
    empty = total[:, 0] == 0
    if empty.any():
        reference[empty] = uniform[empty, None]
    used = counts > 0.
    used &= eligible
    if used.all():
        validation_counts = counts.ravel()
        empirical = reference.ravel()
        baseline = uniform[0]
    else:
        validation_counts = counts[used]
        empirical = reference[used]
        baseline = np.repeat(uniform, used.sum(axis=1))
    del reference, used

    # Only the pure empirical endpoint can have zero probability. Keep
    # the original arithmetic and reduction order for the validation score.
    p = np.empty(validation_counts.size, dtype=np.result_type(empirical, np.float64))
    scaled = np.empty_like(baseline)

    def loss(weight):
        np.multiply(1. - weight, empirical, out=p)
        np.multiply(weight, baseline, out=scaled)
        np.add(p, scaled, out=p)
        np.log(p, out=p)
        return -float(validation_counts @ p)

    result = minimize_scalar(loss, bounds=(0., 1.), method='bounded', options={'xatol': 1e-7})
    if not result.success:
        raise ValueError('Could not fit empirical urn site weights.')
    empirical_loss = np.inf if (empirical <= 0.).any() else loss(0.)
    # The bounded solver has already evaluated result.x. Preserve the
    # preference for zero, then the interior optimum, then one on ties.
    weight = (0., result.x, 1.)[np.argmin((empirical_loss, result.fun, loss(1.)))]
    # Extrapolate at sites with no observed training branches using the
    # mean over sites supported by training data.
    per_site = np.divide(site_counts, support, out=np.zeros_like(site_counts), where=support > 0)
    per_site[support == 0] = per_site[support > 0].mean()
    return (1. - weight) * (per_site / per_site.mean()) + weight, weight


def _event_totals(tensor, routes, *, syn_routes=False):
    """Reduce one sparse branch at a time, without a dense event tensor."""
    if getattr(tensor, 'event_totals', None) is not None:
        totals = tensor.event_totals
        if syn_routes and totals.ndim != 4:
            raise ValueError('Independent urn requires source-resolved synonymous totals. Rebuild the endpoints.')
        if not syn_routes and totals.ndim == 4:
            totals = totals.sum(axis=2)
        return tensor.branch_site, totals
    nb, ns, ng, na, nd = tensor.shape
    site = np.zeros((nb, ns))
    shape = (na, nd) if routes else (ng, nd)
    if syn_routes:
        shape = (ng, na, nd)
    totals = np.zeros((nb, *shape))
    for b, s, group, source, dest, weight in tensor.iter_branch_coordinates():
        site[b] = np.bincount(s, weights=weight, minlength=ns)
        first = source if routes else group
        if syn_routes:
            first = group * na + source
        totals[b] = np.bincount(first * nd + dest, weights=weight, minlength=totals[b].size).reshape(shape)
    return site, totals


def _route_rates(count, exposure):
    other = np.maximum(exposure.sum() - exposure, 0.)
    pooled = np.divide(count.sum(axis=0), other, out=np.zeros_like(exposure), where=other > 0.)
    rates = ((count + ROUTE_PRIOR_COUNT) * pooled
             / (exposure[:, None] * pooled + ROUTE_PRIOR_COUNT))
    np.fill_diagonal(rates, 0.)
    return rates


def _pool_n_totals(count, exposure, routes, eval_profile, eval_effort):
    training_flux = (exposure[:, None] * routes).sum()
    scale = count.sum() / training_flux if training_flux > 0. else 0.
    return eval_profile.sum(axis=1) * (scale * eval_effort)[:, None]


def _allocate_branch_totals(profile, observed, channel):
    """Distribute each branch's observed mass over all its possible destinations."""
    weights = profile.reshape(len(observed), -1)
    norm = weights.sum(axis=1)
    if ((observed > 0.) & (norm == 0.)).any():
        raise ValueError(f'Cannot allocate positive branch {channel} mass to compatible destinations.')
    scale = np.divide(observed, norm, out=np.zeros_like(observed), where=norm > 0.)
    return (weights * scale[:, None]).reshape(profile.shape)


def _overlaps(combos, inclusions, *, allow_dense=True):
    # Dense fold pairs share most of their branch rows. Reuse the dot
    # products without gathering a pair-by-site array for each destination.
    n = len(inclusions)
    if allow_dense and combos.shape[1] == 2 and n <= 512 and len(combos) * 8 >= n * n:
        left, right = combos.T
        return (inclusions @ inclusions.T)[left, right]
    return omega._calc_cb_site_overlap(combos, inclusions, np.float64)


class _InclusionCache:
    """Cache single-branch Wallenius profiles for one fixed empirical_all fit."""

    def __init__(self, site_count, destinations, budget=64 << 20):
        self.rows = OrderedDict()
        # All cached rows span the same sites. Allow for the key, array
        # header and LRU entry in addition to the float64 profile.
        self.capacity = budget // (site_count * 8 + 512)
        # The lexicographic walk changes its suffix most often. For long
        # sequences reserve space for the first branches across destinations
        # instead of cycling the whole cache once per batch.
        self.limit = self.capacity // destinations

    def profiles(self, weights, draws, g, ids, group, dest):
        # Keep the vectorized single-draw calculation intact. Removing even
        # one of its rows could switch the batch to scalar normalization.
        small = draws <= 1.
        bulk = np.count_nonzero(small) >= omega.WALLENIUS_SINGLE_DRAW_BATCH_MIN
        if bulk and small[:self.limit].all():
            return omega.wallenius_inclusion_profiles(weights, draws, g)
        keys = [(group, dest, int(bid)) if not bulk or not single else None
                for bid, single in zip(ids[:self.limit], small)]
        hits = []
        for i, key in enumerate(keys):
            if key in self.rows:
                hits.append(i)
                self.rows.move_to_end(key)
        if not hits:
            result = omega.wallenius_inclusion_profiles(weights, draws, g)
        else:
            result = np.empty(weights.shape, dtype=np.float64)
            for i in hits:
                result[i] = self.rows[keys[i]]
            if len(hits) == len(ids):
                return result
            missing = np.ones(len(ids), dtype=bool)
            missing[hits] = False
            result[missing] = omega.wallenius_inclusion_profiles(weights[missing], draws[missing], g)
        # Own each row, so an evicted array cannot retain a full batch.
        for i, key in enumerate(keys):
            if key is None or key in self.rows:
                continue
            if len(self.rows) == self.capacity:
                self.rows.popitem(last=False)
            self.rows[key] = result[i].copy()
        return result


def _add_group_overlaps(result, combos, profile, totals, g, cache=None, ids=None, group=None):
    use_any = 'any2any' in result
    use_spe = 'any2spe' in result
    # A pair can occur in both sparse and dense draw blocks. Switching
    # between a Gram matrix and row sums changes the last bits and can
    # break exact ties in the maximum-K permutation test.
    allow_dense = g.get('site_index_mode') != 'max_k'
    all_dest = np.zeros(profile.shape[:2]) if use_any else None
    for dest, (weights, draws) in enumerate(zip(np.moveaxis(profile, -1, 0), totals.T)):
        if not draws.any():
            continue
        if cache is None:
            included = omega.wallenius_inclusion_profiles(weights, draws, g)
        else:
            included = cache.profiles(weights, draws, g, ids, group, dest)
        if use_any:
            all_dest += included
        if use_spe:
            result['any2spe'] += _overlaps(combos, included, allow_dense=allow_dense)
    if use_any:
        result['any2any'] += _overlaps(combos, all_dest, allow_dense=allow_dense)


@dataclass
class _BranchData:
    parents: np.ndarray
    in_scope: np.ndarray
    groups: list
    eligible: np.ndarray
    aa_parent: np.ndarray
    aa_rows: np.ndarray
    effort: np.ndarray
    ns_counts: np.ndarray | None
    route_totals: np.ndarray
    syn_totals: np.ndarray
    regions: list | None = None
    _: KW_ONLY
    n_counts: np.ndarray | None = None
    s_counts: np.ndarray | None = None
    lengths: np.ndarray | None = None
    fit_key: tuple = ()

    def __post_init__(self):
        if self.lengths is None:
            self.lengths = self.eligible.sum(axis=1)

    @property
    def n_site_rates(self):
        return 'n' if self.n_counts is not None else 'ns'


def _fit_key(g):
    return (asrv.urn_estimator(g), asrv.urn_n_site_rates(g), g.get('urn_n_regions'),
            g.get('omega_pvalue_rounding', 'stochastic'), g.get('urn_wallenius_expectation', 'auto'))


def _branch_data(g, nonsyn, syn):
    key = _fit_key(g)
    estimator, n_site_rates, *_ = key
    independent = estimator == 'independent'
    eligible = np.asarray(nonsyn.eligible, dtype=bool)
    nodes = tuple(g['tree'].traverse())
    parents = np.zeros(len(nodes), dtype=int)
    in_scope = np.zeros(len(nodes), dtype=bool)
    for node in nodes:
        if not ete.is_root(node):
            i = int(ete.get_prop(node, 'numerical_label'))
            parents[i] = int(ete.get_prop(node.up, 'numerical_label'))
            in_scope[i] = not ete.is_root(node.up)
    n_sites, route_totals = _event_totals(nonsyn, routes=True)
    s_sites, syn_totals = _event_totals(syn, routes=False, syn_routes=independent)
    ns_counts = None if independent else n_sites + s_sites
    lengths = eligible.sum(axis=1)
    mass = n_sites if independent else ns_counts
    effort = np.divide(mass.sum(axis=1), lengths, out=np.zeros(len(eligible)), where=lengths > 0)
    groups = [np.asarray(g['synonymous_indices'][a], dtype=int) for a in g['amino_acid_orders']]
    state = g['state_cdn']
    aa_membership = np.zeros((state.shape[2], len(groups)))
    for i, group in enumerate(groups):
        aa_membership[group, i] = 1.
    # Siblings share a parental distribution. Project each internal node
    # once, without gathering a second copy of the complete codon tensor.
    unique, aa_rows = np.unique(parents, return_inverse=True)
    aa_parent = np.empty((len(unique), state.shape[1], len(groups)))
    for row, parent in enumerate(unique):
        np.matmul(state[parent], aa_membership, out=aa_parent[row])
    return _BranchData(parents, in_scope, groups, eligible, aa_parent, aa_rows, effort,
                       ns_counts, route_totals, syn_totals,
                       regions=_regional_n_counts(g, n_sites) if g.get('urn_n_regions') else None,
                       n_counts=n_sites if n_site_rates == 'n' else None, s_counts=s_sites if independent else None,
                       lengths=lengths, fit_key=key)


@dataclass
class _Rates:
    n_rate: np.ndarray
    s_rate: np.ndarray
    routes: np.ndarray
    count: np.ndarray
    exposure: np.ndarray
    uniform: float
    s_draw_totals: np.ndarray | None = None
    cache: _InclusionCache | None = None
    s_routes: list[np.ndarray] | None = None
    s_uniform: float | None = None


def _parent_exposure(data, train, site_rate, eligible):
    # Retain the site reduction within each branch and reduce across all
    # branches only once. Bound the advanced-indexing copy to about 16 MiB.
    rows = data.aa_rows[train]
    step = max(1, (16 * 1024**2) // max(1, data.aa_parent[0].nbytes))
    if len(rows) <= step:
        return np.einsum('b,bs,bsa->a', data.effort[train], site_rate * eligible,
                         data.aa_parent[rows], optimize=True)
    exposure = np.empty((len(train), data.aa_parent.shape[2]))
    for start in range(0, len(rows), step):
        sl = slice(start, start + step)
        np.einsum('bsa,bs->ba', data.aa_parent[rows[sl]], site_rate * eligible[sl], out=exposure[sl])
    return data.effort[train] @ exposure


def _fit(data, train):
    """Historical N+S route exposure for pooled and held-out estimators."""
    mass = data.ns_counts[train]
    eligible = data.eligible[train]
    lengths = data.lengths[train]
    support = eligible.sum(axis=0)
    ns_sum = mass.sum(axis=0)
    ns_rate, uniform = _fit_site_rates(mass, eligible, ns_sum, support, lengths)
    del mass
    exposure = _parent_exposure(data, train, ns_rate, eligible)
    count = data.route_totals[train].sum(axis=0)
    routes = _route_rates(count, exposure)
    # Keep the S estimator used in the ECN study, including its fixed prior.
    s_rate = np.divide(ns_sum * len(train), support,
                       out=np.zeros_like(ns_rate), where=support > 0) + 0.5
    # Only the N allocation profile changes. The route fit above and
    # the effort used to predict held-out N totals always use N+S.
    n_rate = ns_rate
    if data.n_counts is not None:
        n_mass = data.n_counts[train]
        n_rate, uniform = _fit_site_rates(n_mass, eligible, n_mass.sum(axis=0), support, lengths)
    return _Rates(n_rate, s_rate / s_rate.mean(), routes, count, exposure, float(uniform))


def _codon_opportunity(state, data, train, site_rate):
    # First reduce sites to codon exposures, without materializing a copy of
    # the branch-by-site-by-codon state tensor for all training branches.
    codon_exposure = np.empty((len(train), state.shape[2]))
    for i, b in enumerate(train):
        codon_exposure[i] = (site_rate * data.eligible[b]) @ state[data.parents[b]]
    return codon_exposure


def _fit_independent(state, data, train):
    """Fit each channel once, using its own events for site rates and effort."""
    eligible = data.eligible[train]
    n_rate, n_uniform = fit_site_rates(data.n_counts[train], eligible)
    s_rate, s_uniform = fit_site_rates(data.s_counts[train], eligible)
    exposure = _parent_exposure(data, train, n_rate, eligible)
    count = data.route_totals[train].sum(axis=0)
    routes = _route_rates(count, exposure)

    # Reduce sites before training codon routes. The prior pools destinations
    # within a family, but the branch total is shared across all families.
    opportunity = _codon_opportunity(state, data, train, s_rate)
    observed = data.syn_totals[train]
    total = observed.sum(axis=(1, 2, 3))
    s_exposure = (total / data.lengths[train]) @ opportunity
    s_count = observed.sum(axis=0)
    s_routes = []
    draws = np.zeros(data.syn_totals.shape[:3])
    for i, group in enumerate(data.groups):
        size = len(group)
        route = _route_rates(s_count[i, :size, :size], s_exposure[group])
        s_routes.append(route)
        draws[train, i, :size] = opportunity[:, group] @ route
    draws[train] = _allocate_branch_totals(draws[train], total, 'S')
    return _Rates(n_rate, s_rate, routes, count, exposure, float(n_uniform),
                  s_draw_totals=draws, s_routes=s_routes, s_uniform=float(s_uniform))


def _pool_s_destinations(state, data, train, site_rate):
    """Allocate each branch's observed S total using pooled counts per opportunity."""
    observed = data.syn_totals[train]
    total = observed.sum(axis=(1, 2))
    draws = np.zeros_like(data.syn_totals)
    if not total.any():
        return draws
    codon_exposure = _codon_opportunity(state, data, train, site_rate)
    opportunity = np.zeros_like(observed)
    for i, group in enumerate(data.groups):
        if len(group) > 1:
            opportunity[:, i, :len(group)] = codon_exposure[:, group] @ (1. - np.eye(len(group)))
    effort = total / data.lengths[train]
    exposure = np.einsum('b,bgd->gd', effort, opportunity)
    mass = observed.sum(axis=0)
    if ((mass > 0.) & (exposure == 0.)).any():
        raise ValueError('Positive synonymous destination mass has no eligible parental opportunity.')
    rate = np.divide(mass, exposure, out=np.zeros_like(mass), where=exposure > 0.)
    draws[train] = _allocate_branch_totals(opportunity * rate, total, 'S')
    return draws


def fit_all_branches(g, nonsyn, syn):
    data = _branch_data(g, nonsyn, syn)
    train = np.flatnonzero(data.in_scope & (data.lengths > 0))
    g['_asrv_training_ids'] = train
    rates = None
    if train.size:
        if data.s_counts is not None:
            rates = _fit_independent(g['state_cdn'], data, train)
        else:
            rates = _fit(data, train)
            rates.s_draw_totals = _pool_s_destinations(g['state_cdn'], data, train, rates.s_rate)
        if g.get('search_strategy') == 'site_index' and data.regions is None:
            destinations = rates.routes.shape[1] + sum(len(group) for group in data.groups if len(group) > 1)
            cache = _InclusionCache(len(rates.s_rate), destinations)
            if cache.limit:
                rates.cache = cache
    g['_empirical_urn_uniform_weight'] = rates.uniform if rates is not None else None
    g['_empirical_urn_s_uniform_weight'] = rates.s_uniform if rates is not None else None
    return data, rates


def _score(g, combos, select, data, rates, stats, out):
    ids, inverse = np.unique(combos[select], return_inverse=True)
    local = inverse.reshape(-1, combos.shape[1])
    n_counts = {stat: np.zeros(len(local)) for stat in stats}
    s_counts = {stat: np.zeros(len(local)) for stat in stats}
    # Gathering all selected parents would copy a second branch-by-site-by-AA
    # tensor. Fill the destination weights one branch at a time.
    regions = data.regions if data.regions is not None else [(slice(None), None)]
    for sites, masses in regions:
        site_rate = rates.n_rate[sites]
        n_weights = np.empty((len(ids), site_rate.size, rates.routes.shape[1]),
                             dtype=np.result_type(data.aa_parent, rates.routes, site_rate))
        for row, branch in enumerate(ids):
            np.matmul(data.aa_parent[data.aa_rows[branch], sites], rates.routes, out=n_weights[row])
            n_weights[row] *= (site_rate * data.eligible[branch, sites])[:, None]
        if g.get('asrv') == 'empirical_all':
            observed = data.route_totals[ids].sum(axis=(1, 2)) if masses is None else masses[ids]
            n_total = _allocate_branch_totals(n_weights.sum(axis=1), observed, 'N')
        else:
            n_total = _pool_n_totals(rates.count, rates.exposure, rates.routes, n_weights, data.effort[ids])
        _add_group_overlaps(n_counts, local, n_weights, n_total, g, rates.cache, ids, 'N')
        del n_weights
    state = g['state_cdn']
    s_rate = rates.s_rate * data.eligible[ids]
    s_draws = data.syn_totals if rates.s_draw_totals is None else rates.s_draw_totals
    parent_ids = data.parents[ids, None]
    by_codon = state.transpose(0, 2, 1)
    for i, group in enumerate(data.groups):
        if len(group) < 2:
            continue
        # Gather whole site vectors rather than indexing each scalar separately.
        parent = by_codon[parent_ids, group].transpose(0, 2, 1)
        routes = rates.s_routes[i] if rates.s_routes is not None else (1. - np.eye(len(group)))
        s_weights = (parent @ routes) * s_rate[:, :, None]
        _add_group_overlaps(s_counts, local, s_weights, s_draws[ids, i, :len(group)], g,
                            rates.cache, ids, i)
    for kind, values in (('N', n_counts), ('S', s_counts)):
        for stat, expected in values.items():
            out['EC' + kind + stat][select] = expected


def expected_counts(g, pairs, nonsyn, syn, stats):
    """Estimate EC with one all-branch fit, or the original held-out pair folds."""
    combos = pairs  # Keep the original pairs= keyword for pairwise callers.
    stats = tuple(stats)
    all_branches = g.get('asrv') == 'empirical_all'
    if combos.ndim != 2 or combos.shape[1] < 2 or (not all_branches and combos.shape[1] != 2):
        raise ValueError('Empirical urn expects branch combinations (pairs only for cross-fitting).')
    if not set(stats).issubset(SUPPORTED_STATS):
        raise ValueError('Empirical urn expects destination-based statistics.')
    out = {'EC' + kind + stat: np.full(len(combos), np.nan) for kind in ('N', 'S') for stat in stats}
    if not len(combos):
        return out
    if all_branches:
        prepared = g.get('_empirical_urn_fit')
        if prepared is not None and prepared[0].fit_key != _fit_key(g):
            prepared = g['_empirical_urn_fit'] = fit_all_branches(g, nonsyn, syn)
        data, rates = prepared if prepared is not None else fit_all_branches(g, nonsyn, syn)
        select = data.in_scope[combos].all(axis=1)
        if rates is not None and select.any():
            _score(g, combos, select, data, rates, stats, out)
        return out

    data = _branch_data(g, nonsyn, syn)
    valid = data.in_scope[combos].all(axis=1)
    training_ids = np.flatnonzero(data.in_scope & (data.lengths > 0))
    g['_asrv_training_ids'] = training_ids
    folds = np.sort(combos % FOLD_COUNT, axis=1)
    diagnostics = []
    for a, b in combinations_with_replacement(range(FOLD_COUNT), 2):
        select = valid & (folds[:, 0] == a) & (folds[:, 1] == b)
        if not select.any():
            continue
        train = training_ids[~np.isin(training_ids % FOLD_COUNT, (a, b))]
        uniform = None
        if train.size:
            rates = _fit(data, train)
            _score(g, combos, select, data, rates, stats, out)
            uniform = rates.uniform
        diagnostics.append(dict(held_out_folds=[a, b], training_count=len(train), uniform_weight=uniform))
    g['_empirical_urn_folds'] = diagnostics
    return out
