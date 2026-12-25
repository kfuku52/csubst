import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from csubst import asrv, empirical_urn, ete, tree
from csubst.substitution_sparse import SparseSubstitutionTensor


def test_cv_site_profile_uses_only_observed_cells():
    counts = np.array([[0., 3., 1.], [0., 3., 0.], [0., 0., 1.]])
    eligible = np.array([[True, True, True], [True, True, False], [True, False, True]])
    rate, weight = empirical_urn.fit_site_rates(counts, eligible)
    np.testing.assert_allclose(rate, [0., 2.25, .75])
    assert weight == 0.


def test_cv_site_profile_uses_uniform_when_branch_patterns_disagree():
    rate, weight = empirical_urn.fit_site_rates(np.eye(3), np.ones((3, 3), dtype=bool))
    np.testing.assert_array_equal(rate, np.ones(3))
    assert weight == 1.


def test_dense_validation_recovers_interior_log_score_optimum():
    counts = np.array([[9., 1.], [2., 1.]])
    rate, weight = empirical_urn.fit_site_rates(counts, np.ones_like(counts, dtype=bool))
    # Each row predicts the other. Check the stationary point directly
    # using the derivative of the strictly concave held-out log score.
    assert 0. < weight < 1.
    slope = (-9 / (4 - weight) + 1 / (2 + weight)
             - 8 / (9 - 4 * weight) + 4 / (1 + 4 * weight))
    assert abs(slope) < 1e-6
    np.testing.assert_allclose(rate, (1 - weight) * np.array([22., 4.]) / 13 + weight)


def _tensor(events):
    matrix = csr_matrix(events.transpose(0, 2, 3, 4, 1).reshape(len(events), -1))
    result = SparseSubstitutionTensor(events.shape, events.dtype, matrix=matrix)
    result.eligible = np.ones(events.shape[:2], dtype=bool)
    return result


def _example():
    tr = tree.add_numerical_node_labels(ete.PhyloNode(
        '(((A:1,B:1):1,(C:1,D:1):1):1,((E:1,F:1):1,(G:1,H:1):1):1);', format=1,
    ))
    ids = {node.name: int(ete.get_prop(node, 'numerical_label')) for node in ete.iter_leaves(tr)}
    size = len(tuple(tr.traverse()))
    state = np.broadcast_to([.05, .45, .4, .1], (size, 4, 4))
    n = np.zeros((size, 4, 1, 2, 2))
    s = np.zeros((size, 4, 2, 2, 2))
    n[:, 0, 0, 0, 1] = .3
    n[:, 1, 0, 1, 0] = .2
    s[:, 0, 0, 0, 1] = .4
    s[:, 2, 0, 1, 0] = .3
    g = {'tree': tr, 'state_cdn': state, 'amino_acid_orders': ['A', 'B'],
         'synonymous_indices': {'A': [0, 1], 'B': [2, 3]}}
    return g, ids, n, s


def _masked_example():
    g, ids, n, s = _example()
    # A singleton N observation makes the N-only uniform weight nonzero.
    n[ids['B'], 2, 0, 0, 1] = .08
    eligible = np.ones(n.shape[:2], dtype=bool)
    eligible[:, 3] = False
    eligible[ids['D'], 1] = False
    eligible[ids['H']] = False
    n[~eligible] = s[~eligible] = 0.
    g['state_cdn'] = g['state_cdn'].copy()
    g['state_cdn'][:, 2] = [.45, .45, .05, .05]
    return g, ids, n, s, eligible


def test_legacy_positional_branch_data_preserves_combined_fit():
    g, _, n, s, eligible = _masked_example()
    g['urn_n_site_rates'] = 'ns'
    nonsyn, syn = _tensor(n), _tensor(s)
    nonsyn.eligible = syn.eligible = eligible
    source, expected = empirical_urn.fit_all_branches(g, nonsyn, syn)
    train = g['_asrv_training_ids']

    # The original positional constructor supplies only combined N+S counts.
    data = empirical_urn._BranchData(
        source.parents, source.in_scope, source.groups, eligible, source.aa_parent,
        source.aa_rows, source.effort, source.ns_counts, source.route_totals, source.syn_totals,
    )
    assert data.n_site_rates == 'ns'
    np.testing.assert_array_equal(data.lengths, eligible.sum(axis=1))
    rates = empirical_urn._fit(data, train)
    rates.s_draw_totals = empirical_urn._pool_s_destinations(g['state_cdn'], data, train, rates.s_rate)
    assert rates.uniform == expected.uniform
    for attr in ('n_rate', 's_rate', 'routes', 'exposure', 's_draw_totals'):
        np.testing.assert_array_equal(getattr(rates, attr), getattr(expected, attr))


@pytest.mark.parametrize('streamed', [False, True])
def test_n_only_replaces_all_branch_allocation_after_combined_fit(tmp_path, monkeypatch, streamed):
    g, ids, n, s, eligible = _masked_example()
    g.update(asrv='empirical_all', search_strategy='site_index', urn_n_site_rates='ns')
    n_sites, s_sites = [events.sum(axis=(2, 3, 4)) for events in (n, s)]
    if streamed:
        nonsyn = SimpleNamespace(branch_site=n_sites, event_totals=n[:, :, 0].sum(axis=1))
        syn = SimpleNamespace(branch_site=s_sites, event_totals=s.sum(axis=(1, 3)))
        n_sites.flags.writeable = s_sites.flags.writeable = False
    else:
        nonsyn, syn = _tensor(n), _tensor(s)
        monkeypatch.setattr(SparseSubstitutionTensor, 'to_dense', lambda *a: pytest.fail('dense events'))
    nonsyn.eligible = syn.eligible = eligible
    combos = np.array([[ids['A'], ids['E']], [ids['B'], ids['D']]])
    stats = ('any2any', 'any2spe')

    data, old = g['_empirical_urn_fit'] = empirical_urn.fit_all_branches(g, nonsyn, syn)
    train = g['_asrv_training_ids']
    assert ids['H'] not in train
    mask = eligible[train]
    ns = (n_sites + s_sites)[train]
    ns_rate, ns_weight = empirical_urn.fit_site_rates(ns, mask)
    np.testing.assert_array_equal(old.n_rate, ns_rate)
    assert old.uniform == ns_weight
    effort = ns.sum(axis=1) / mask.sum(axis=1)
    expected_exposure = np.einsum('b,bs,bsa->a', effort, mask * ns_rate, data.aa_parent[data.aa_rows[train]])
    np.testing.assert_allclose(old.exposure, expected_exposure, rtol=1e-13)
    expected_s = ns.sum(axis=0) * len(train) / np.maximum(mask.sum(axis=0), 1) + .5
    np.testing.assert_allclose(old.s_rate, expected_s / expected_s.mean())
    legacy = empirical_urn.expected_counts(g, combos, nonsyn, syn, stats)

    # Reuse the old fit with just its N profile replaced and a fresh inclusion cache.
    n_rate, weight = empirical_urn.fit_site_rates(n_sites[train], mask)
    assert weight != ns_weight
    assert n_rate[3] == pytest.approx(1.)
    reference = empirical_urn.fit_all_branches(g, nonsyn, syn)
    reference[1].n_rate = n_rate
    expected = empirical_urn.expected_counts(dict(g, _empirical_urn_fit=reference), combos, nonsyn, syn, stats)

    # Changing the mode must also invalidate profiles cached by the previous fit.
    g['urn_n_site_rates'] = 'n'
    actual = empirical_urn.expected_counts(g, combos, nonsyn, syn, stats)
    current = g['_empirical_urn_fit'][1]
    np.testing.assert_array_equal(current.n_rate, n_rate)
    for attr in ('exposure', 'count', 'routes', 's_rate', 's_draw_totals'):
        np.testing.assert_array_equal(getattr(current, attr), getattr(old, attr))
    for stat in stats:
        np.testing.assert_array_equal(actual['ECN' + stat], expected['ECN' + stat])
        assert not np.allclose(actual['ECN' + stat], legacy['ECN' + stat])
        np.testing.assert_array_equal(actual['ECS' + stat], legacy['ECS' + stat])
    path = tmp_path / 'urn.json'
    asrv.write_provenance(g, path)
    record = json.loads(path.read_text())['empirical_urn']
    assert record['estimator'] == 'pooled'
    assert record['n_site_rates'] == 'n'
    assert record['uniform_weight'] == current.uniform == weight
    assert record['route_exposure_site_rates'] == record['s_site_rates'] == 'ns'


@pytest.mark.parametrize('mode, fits', [('n', 2), ('ns', 1)])
def test_cross_fit_uses_only_training_mass_for_each_rate_and_weight(tmp_path, monkeypatch, mode, fits):
    g, ids, n, s, eligible = _masked_example()
    g.update(asrv='empirical', urn_n_site_rates=mode)
    nonsyn, syn = _tensor(n), _tensor(s)
    nonsyn.eligible = syn.eligible = eligible
    pairs = np.array([[ids['A'], ids['E']], [ids['A'], ids['C']], [ids['B'], ids['F']]])
    n_sites, s_sites = [events.sum(axis=(2, 3, 4)) for events in (n, s)]
    observed = []
    fit = empirical_urn._fit_site_rates

    def capture(counts, mask, *args):
        observed.append((counts, mask))
        return fit(counts, mask, *args)

    monkeypatch.setattr(empirical_urn, '_fit_site_rates', capture)
    result = empirical_urn.expected_counts(g, pairs, nonsyn, syn, ['any2spe'])
    monkeypatch.setattr(empirical_urn, '_fit_site_rates', fit)
    assert np.isfinite(result['ECNany2spe']).all()
    path = tmp_path / 'urn.json'
    asrv.write_provenance(g, path)
    record = json.loads(path.read_text())['empirical_urn']
    assert record['n_site_rates'] == mode
    folds = np.unique(np.sort(pairs % 4, axis=1), axis=0)
    assert len(observed) == len(folds) * fits
    assert len(record['folds']) == len(folds)
    for i, held_out in enumerate(folds):
        pool = g['_asrv_training_ids']
        train = pool[~np.isin(pool % 4, held_out)]
        combined = (n_sites + s_sites)[train]
        for j, counts in enumerate([combined, n_sites[train]][:fits]):
            mass, mask = observed[i * fits + j]
            np.testing.assert_array_equal(mass, counts)
            np.testing.assert_array_equal(mask, eligible[train])
        _, weight = empirical_urn.fit_site_rates(n_sites[train] if mode == 'n' else combined, eligible[train])
        assert record['folds'][i] == dict(held_out_folds=held_out.tolist(),
                                          training_count=len(train), uniform_weight=weight)


def test_empty_n_mass_has_uniform_allocation_without_changing_s():
    g, ids, n, s = _example()
    g['asrv'] = 'empirical_all'
    n.fill(0.)
    nonsyn, syn = _tensor(n), _tensor(s)
    _, fit = empirical_urn.fit_all_branches(g, nonsyn, syn)
    assert fit.uniform == 1.
    np.testing.assert_array_equal(fit.n_rate, 1.)
    pairs = np.array([[ids['A'], ids['B']]])
    result = empirical_urn.expected_counts(g, pairs, nonsyn, syn, ['any2spe'])
    assert result['ECNany2spe'][0] == 0.
    assert result['ECSany2spe'][0] > 0.


def test_pair_uses_its_fold_outside_training_even_if_other_pairs_are_requested():
    g, ids, n, s = _example()
    g['asrv'] = 'empirical'
    stats = ('any2any', 'any2spe')
    first = np.array([[ids['A'], ids['E']]])
    only_pair = empirical_urn.expected_counts(g, first, _tensor(n), _tensor(s), stats)
    # Keep the branch-wide N+S count fixed while swapping the N destination
    # on an evaluation branch. It cannot affect this pair's training fit.
    n[ids['A'], 0, 0, 1, 0] = n[ids['A'], 0, 0, 0, 1]
    n[ids['A'], 0, 0, 0, 1] = 0.
    batch = np.concatenate((first, [[ids['B'], ids['F']]]))
    with_more_pairs = empirical_urn.expected_counts(g, batch, _tensor(n), _tensor(s), stats)
    for key, counts in only_pair.items():
        assert np.isfinite(counts).all()
        np.testing.assert_allclose(with_more_pairs[key][0], counts[0])
    for kind in ('ECN', 'ECS'):
        assert (with_more_pairs[kind + 'any2any'] >= with_more_pairs[kind + 'any2spe']).all()


def test_all_branch_fit_includes_evaluation_branches_and_preserves_masks():
    g, ids, n, s = _example()
    g['asrv'] = 'empirical_all'
    trio = np.array([[ids['A'], ids['E'], ids['F']]])
    pair = trio[:, :2]
    stats = ('any2any', 'any2spe')

    def counts(combos):
        return empirical_urn.expected_counts(g, combos, _tensor(n), _tensor(s), stats)

    initial = counts(pair)
    assert set(pair[0]).issubset(g['_asrv_training_ids'])
    n[ids['A'], 0, 0, 1, 0] = n[ids['A'], 0, 0, 0, 1]
    n[ids['A'], 0, 0, 0, 1] = 0.
    changed = counts(pair)
    assert not np.isclose(changed['ECNany2spe'], initial['ECNany2spe']).item()
    # Add an invalid root branch in a second row. It must not affect the first.
    root = int(ete.get_prop(g['tree'], 'numerical_label'))
    batch = np.concatenate((trio, [[ids['A'], ids['E'], root]]))
    for key, vals in counts(batch).items():
        assert np.isnan(vals[1])
        assert 0 < vals[0] < changed[key][0]


def test_all_branch_n_uses_observed_branch_totals_and_pooled_destination_shares():
    g, ids, n, s = _example()
    g['asrv'] = 'empirical_all'
    a, e, f, z = (ids[name] for name in ('A', 'E', 'F', 'G'))
    # Give each branch one expected event (N+S) across four equally weighted
    # sites. E has the opposite N destination to A, and G has only S events.
    total = np.full(len(n), .5)
    total[[a, e, f, z]] = [.2, .8, .3, 0.]
    sites = n.shape[1]
    n.fill(0.)
    s.fill(0.)
    n[:, :, 0, 0, 1] = total[:, None] / sites
    n[e, :, 0, 0, 1] = 0.
    n[e, :, 0, 1, 0] = total[e] / sites
    s[:, :, 0, 0, 1] = (1. - total[:, None]) / sites
    nonsyn, syn = _tensor(n), _tensor(s)
    g['_empirical_urn_fit'] = empirical_urn.fit_all_branches(g, nonsyn, syn)
    # Equal parental amino-acid frequencies make the destination shares
    # equal to the pooled observed proportions on these eligible branches.
    dest = n[g['_asrv_training_ids']].sum(axis=(0, 1, 2, 3))
    share = dest / dest.sum()
    for combos in (np.array([[a, e], [e, z]]), np.array([[a, e, f], [a, e, z]])):
        k = combos.shape[1]
        expected = total[combos].prod(axis=1) / sites**(k - 1)
        counts = empirical_urn.expected_counts(g, combos, nonsyn, syn, ('any2any', 'any2spe'))
        np.testing.assert_allclose(counts['ECNany2any'], expected)
        np.testing.assert_allclose(counts['ECNany2spe'], expected * (share**k).sum())
        assert counts['ECSany2spe'][1] > 0.

    g['asrv'] = 'empirical'
    legacy = empirical_urn.expected_counts(g, np.array([[e, z]]), nonsyn, syn, ('any2any',))
    assert legacy['ECNany2any'][0] > 0.


def test_s_pool_preserves_branch_mass_and_accounts_for_masked_parental_opportunities():
    groups = [np.array([2, 0]), np.array([3, 1]), np.array([4])]
    state = np.eye(5)[[[0, 3, 2], [1, 0, 3]]]
    eligible = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]], dtype=bool)
    counts = np.zeros((4, 3, 2))
    counts[0, 0, 0] = 6.  # destination 2
    counts[1, 1, 1] = 4.  # destination 1
    counts[3, 0, 1] = 100.  # outside training
    data = SimpleNamespace(groups=groups, parents=[0, 1, 0, 1], eligible=eligible,
                           lengths=eligible.sum(axis=1), syn_totals=counts)
    train = np.arange(3)
    rate = np.array([1., 2., 3.])
    draws = empirical_urn._pool_s_destinations(state, data, train, rate)
    # Rates per opportunity are 6 / (2 * 1) and 4 / (2 * 2 + 2 * 3).
    # Branch 0 allocates 6 draws in the ratio 3 : 0.8 across two families.
    expected = np.zeros_like(counts)
    expected[0, 0, 0], expected[0, 1, 1] = 90 / 19, 24 / 19
    expected[1, 1, 1] = 4.
    np.testing.assert_allclose(draws, expected)
    counts[train] = 0.
    np.testing.assert_array_equal(empirical_urn._pool_s_destinations(state, data, train, rate), 0.)


def test_only_all_branch_s_scores_are_invariant_to_swapping_observed_destinations():
    g, ids, n, s = _example()
    a, c = ids['A'], ids['C']
    s[c, 0, 0, 0, 1] = 0.
    s[c, 0, 1, 1, 0] = .4
    stats = ('any2spe', 'any2any')

    def score(mode, branches):
        g['asrv'] = mode
        return empirical_urn.expected_counts(g, np.array([branches]), _tensor(n), _tensor(s), stats)

    pair = [a, ids['E']]
    cases = [('empirical', pair), ('empirical_all', pair), ('empirical_all', [*pair, ids['F']])]
    before = [score(*case) for case in cases]
    s[[a, c], 0] = s[[c, a], 0]
    after = [score(*case) for case in cases]
    assert not np.allclose(before[0]['ECSany2spe'], after[0]['ECSany2spe'])
    for initial, changed in zip(before[1:], after[1:]):
        for key in initial:
            np.testing.assert_allclose(initial[key], changed[key], rtol=1e-13)


def test_same_destination_and_any_destination_triple_have_distinct_products(monkeypatch):
    probs = np.array([[[.2, .3], [.1, .0]], [[.4, .1], [.1, .2]], [[.7, .0], [.1, .3]]])
    monkeypatch.setattr(empirical_urn.omega, 'wallenius_inclusion_profiles', lambda w, draws, g: w)
    out = {stat: np.zeros(1) for stat in ('any2any', 'any2spe')}
    empirical_urn._add_group_overlaps(out, np.array([[0, 1, 2]]), probs, np.ones((3, 2)), {})
    np.testing.assert_allclose(out['any2spe'], [.2 * .4 * .7 + .1 ** 3])
    np.testing.assert_allclose(out['any2any'], [.5 * .5 * .7 + .1 * .3 * .4])


def test_max_k_pair_has_identical_overlap_in_sparse_and_dense_blocks():
    from itertools import combinations

    rng = np.random.default_rng(35)
    profiles = rng.random((12, 971, 1))
    totals = rng.random((12, 1))

    def score(pairs):
        out = {'any2spe': np.zeros(len(pairs))}
        empirical_urn._add_group_overlaps(out, np.array(pairs), profiles, totals, {'site_index_mode': 'max_k'})
        return out['any2spe']

    pairs = list(combinations(range(len(profiles)), 2))
    # Both blocks use all branches but only one reaches the Gram-matrix
    # density threshold. A shared pair must tie without any tolerance.
    sparse = pairs[:11]
    np.testing.assert_array_equal(score(pairs)[:len(sparse)], score(sparse))


@pytest.mark.parametrize('mode', ['independent', 'n', 'ns'])
def test_regional_n_preserves_s_and_accounts_for_removed_alignment_sites(mode):
    g, ids, n, s = _example()
    g.update(asrv='empirical_all', site_index_alignment=np.array([0, 2, 5, 7]), num_input_site=9)
    if mode != 'independent':
        g['urn_n_site_rates'] = mode
    pairs = np.array([[ids['A'], ids['E']]])
    if mode != 'ns':
        # With identical N profiles, regional and whole-branch conditioning coincide.
        n[ids['A'], 0, 0, 0, 1] = .1
        n[ids['A'], 1, 0, 1, 0] = .4
    ns = n.sum(axis=(2, 3, 4))
    groups = empirical_urn._regional_n_counts(dict(g, urn_n_regions='2-2,3-6'), ns)
    np.testing.assert_array_equal(groups[0][0], [0, 3])
    np.testing.assert_array_equal(groups[1][0], [1, 2])
    np.testing.assert_allclose(groups[0][1] + groups[1][1], ns.sum(axis=1))
    with pytest.raises(ValueError, match='overlap'):
        empirical_urn.parse_n_regions('1-4,4-9')
    with pytest.raises(ValueError, match='beyond'):
        empirical_urn._regional_n_counts(dict(g, urn_n_regions='9-10'), ns)

    def estimate(**options):
        return empirical_urn.expected_counts(dict(g, **options), pairs, _tensor(n), _tensor(s), ['any2spe'])

    whole, one, split = estimate(), estimate(urn_n_regions='1-9'), estimate(urn_n_regions='1-1')
    for key in whole:
        np.testing.assert_allclose(whole[key], one[key], rtol=1e-12)
    np.testing.assert_array_equal(whole['ECSany2spe'], split['ECSany2spe'])
    assert not np.allclose(whole['ECNany2spe'], split['ECNany2spe'])


def test_regions_require_the_joint_empirical_all_urn():
    base = dict(urn_n_regions='1-10', asrv='auto', expectation_method='urn')
    assert asrv.effective_mode(base) == 'empirical_all'
    for options in [dict(expectation_method='codon_model'), dict(asrv='empirical')]:
        with pytest.raises(ValueError, match='empirical_all'):
            asrv.validate_options(dict(base, **options))
    with pytest.raises(ValueError, match='Wallenius'):
        asrv.effective_mode(dict(base, urn_model='fisher'))


def test_leave_one_out_all_missing_branch_contributes_no_score():
    counts = np.array([[0., 1., 1.], [1., 1., 0.], [0., 0., 0.]])
    eligible = np.array([[0, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=bool)
    with np.errstate(invalid='raise', divide='raise'):
        rate, weight = empirical_urn.fit_site_rates(counts, eligible)
    expected, expected_weight = empirical_urn.fit_site_rates(counts[:2], eligible[:2])
    np.testing.assert_array_equal(rate, expected)
    assert weight == expected_weight


def test_shared_parent_rows_and_blocked_exposure_match_full_gather():
    g, ids, n, s = _example()
    data = empirical_urn._branch_data(g, _tensor(n), _tensor(s))
    assert data.aa_rows[ids['A']] == data.aa_rows[ids['B']]
    assert len(data.aa_parent) < len(data.parents)
    rng = np.random.default_rng(89)
    data.aa_parent = rng.random((len(data.aa_parent), 1024, 20))
    train = np.tile(np.flatnonzero(data.in_scope), 12)
    eligible = rng.random((len(train), 1024)) > .2
    rate = rng.random(1024)
    expected = np.einsum('b,bs,bsa->a', data.effort[train], rate * eligible,
                         data.aa_parent[data.aa_rows[train]], optimize=True)
    actual = empirical_urn._parent_exposure(data, train, rate, eligible)
    np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-13)


def test_pooled_profile_cache_preserves_scalar_and_bulk_rows_on_eviction():
    rng = np.random.default_rng(891)
    weights = rng.random((24, 73))
    weights[weights < .25] = 0.
    totals = np.array([.3] * 8 + [1.7, 2., 3.3, 4.1] * 4)
    cache = empirical_urn._InclusionCache(73, 1, budget=12 * (73 * 8 + 512))
    g = {}
    # Cross the eight-small-row boundary in both directions, revisit a
    # different ordering, change destination, then force eviction.
    for dest, ids in [(0, np.arange(11)), (0, np.arange(1, 12)), (0, np.arange(12)[::-1]),
                      (1, np.arange(11, 23)), (0, np.arange(12))]:
        w = weights[ids] + dest
        expected = empirical_urn.omega.wallenius_inclusion_profiles(w, totals[ids], {})
        actual = cache.profiles(w, totals[ids], g, ids, 'N', dest)
        np.testing.assert_array_equal(actual, expected)
        assert len(cache.rows) <= 12
        assert all(row.base is None for row in cache.rows.values())


def test_indexed_empirical_profiles_reused_only_within_one_pooled_fit(monkeypatch):
    g, ids, n, s = _example()
    g.update(asrv='empirical_all', search_strategy='site_index')
    n, s = _tensor(n), _tensor(s)
    pair = np.array([[ids['A'], ids['E']]])
    trio = np.array([[ids['A'], ids['E'], ids['F']]])
    stats = ['any2spe']
    expected = empirical_urn.expected_counts(dict(g, search_strategy='expansion'), pair, n, s, stats)
    g['_empirical_urn_fit'] = empirical_urn.fit_all_branches(g, n, s)
    empirical_urn.expected_counts(g, trio, n, s, stats)
    assert g['_empirical_urn_fit'][1].cache.rows
    assert not empirical_urn.fit_all_branches(g, n, s)[1].cache.rows

    def unexpected(*args):
        raise AssertionError('The pair already has both branch profiles.')

    monkeypatch.setattr(empirical_urn.omega, 'wallenius_inclusion_profiles', unexpected)
    actual = empirical_urn.expected_counts(g, pair, n, s, stats)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
