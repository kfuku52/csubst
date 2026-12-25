"""Small, directly enumerable all-branch urns."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from csubst import asrv, empirical_urn, endpoint_io, ete, omega, tree
from csubst.substitution_sparse import SparseSubstitutionTensor


def _case():
    tr = tree.add_numerical_node_labels(ete.PhyloNode('((A:1,B:1)U:1,(C:1,D:1)V:1)R;', format=1))
    ids = {node.name: int(ete.get_prop(node, 'numerical_label')) for node in tr.traverse()}
    groups = {'X': [2, 0, 4], 'Y': [3, 1], 'Z': [5]}
    rng = np.random.default_rng(372)
    state = rng.dirichlet(np.ones(6), (7, 6))
    g = dict(tree=tr, state_cdn=state, amino_acid_orders=list(groups), synonymous_indices=groups,
             expectation_method='urn', asrv='empirical_all', float_tol=1e-12,
             output_stats=['any2any', 'any2spe', 'any2dif'], search_strategy='site_index')
    mask = np.ones((7, 6), dtype=bool)
    mask[:, -1] = False
    mask[ids['B'], 2] = mask[ids['D'], 0] = False
    n = rng.random((7, 6, 1, 3, 3))
    s = rng.random((7, 6, 3, 3, 3))
    for i, group in enumerate(groups.values()):
        s[:, :, i, len(group):, :] = s[:, :, i, :, len(group):] = 0.
    # Each held-out profile is predicted exactly on its eligible sites by
    # the other branches, so the optimum uniform mixture is zero.
    for events, mass in [(n, [.55, .42, .18, .11, .05, 0.]), (s, [.03, .08, .17, .38, .63, 0.])]:
        events *= 1 - np.eye(3)
        events[:, :, 0, :, 0] *= 30
        events *= (mask * mass / events.sum(axis=(2, 3, 4)))[:, :, None, None, None]
    return g, ids, mask, n, s


def _sparse(events, eligible):
    tensor = SparseSubstitutionTensor.from_dense(events)
    tensor.eligible = eligible
    return tensor


def _inclusion(weights, draws):
    # Enumerate the first and second draws without replacement. Every
    # destination in this fixture has less than two expected draws.
    assert 0 <= draws < 2
    if draws == 0:
        return np.zeros_like(weights)
    first = weights / weights.sum()
    if draws <= 1:
        return draws * first
    result = first.copy()
    for site, p in enumerate(first):
        remaining = weights.copy()
        remaining[site] = 0
        result += (draws - 1) * p * remaining / remaining.sum()
    return result


def _direct(events, mask, parents):
    """Dense reference with one parent probability array per substitution group."""
    sites = events.sum(axis=(2, 3, 4))
    total = sites.sum(axis=1)
    rate = np.array([column[valid].mean() for column, valid in zip(sites.T[:-1], mask.T[:-1])])
    rate = np.r_[rate / rate.mean(), 1.]
    weights = np.zeros(events.shape[:-1])
    for i, parent in enumerate(parents):
        count = events[:, :, i].sum(axis=(0, 1))
        size = parent.shape[-1]
        exposure = sum(total[b] / mask[b].sum() * rate[j] * parent[b, j]
                       for b, j in zip(*mask.nonzero()))
        for dest in range(size):
            other = sum(exposure[a] for a in range(size) if a != dest)
            if not other:
                continue
            pooled = count[:, dest].sum() / other
            for source in range(size):
                if source == dest:
                    continue
                route = (count[source, dest] + .5) * pooled / (exposure[source] * pooled + .5)
                weights[:, :, i, dest] += mask * rate * parent[:, :, source] * route
    draws = weights.sum(axis=1)
    draws *= (total / draws.sum(axis=(1, 2)))[:, None, None]
    assert (draws > 1).any()
    inclusion = np.zeros_like(weights)
    for b, group, dest in np.ndindex(draws.shape):
        inclusion[b, :, group, dest] = _inclusion(weights[b, :, group, dest], draws[b, group, dest])
    return rate, inclusion


def test_direct_independent_counts_across_arities_and_statistics(monkeypatch):
    g, ids, mask, n, s = _case()
    train = [ids[name] for name in 'ABCD']
    parent = g['state_cdn'][[ids[name] for name in 'UUVV']]
    families = [parent[:, :, group] for group in g['synonymous_indices'].values()]
    amino = np.stack([family.sum(axis=2) for family in families], axis=2)
    references = {'N': _direct(n[train], mask[train], [amino]), 'S': _direct(s[train], mask[train], families)}
    nonsyn, syn = _sparse(n, mask), _sparse(s, mask)
    monkeypatch.setattr(SparseSubstitutionTensor, 'to_dense', lambda *a: pytest.fail('dense events'))
    _, rates = g['_empirical_urn_fit'] = empirical_urn.fit_all_branches(g, nonsyn, syn)
    np.testing.assert_array_equal(g['_asrv_training_ids'], train)
    assert rates.uniform == rates.s_uniform == 0
    for combos in (np.array([[0, 2], [1, 3]]), np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 1, 2, 3]])):
        cb = pd.DataFrame(np.array(train)[combos], columns=[f'branch_id_{i+1}' for i in range(combos.shape[1])])
        result = omega.get_E(cb, g, nonsyn, syn)
        for channel, (rate, profiles) in references.items():
            np.testing.assert_allclose(rates.n_rate if channel == 'N' else rates.s_rate, rate, rtol=1e-13)
            same = profiles[combos].prod(axis=1).sum(axis=(1, 2, 3))
            any_dest = profiles[combos].sum(axis=-1).prod(axis=1).sum(axis=(1, 2))
            for stat, expected in [('any2spe', same), ('any2any', any_dest), ('any2dif', any_dest - same)]:
                np.testing.assert_allclose(result['EC' + channel + stat], expected, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize('changed', ['N', 'S'])
def test_channel_independence_and_zero_mass(changed):
    g, ids, mask, n, s = _case()
    combos = np.array([[ids['A'], ids['C']], [ids['B'], ids['D']]])

    def score():
        return empirical_urn.expected_counts(g, combos, _sparse(n, mask), _sparse(s, mask), ['any2spe', 'any2any'])

    before = score()
    events = n if changed == 'N' else s
    events[ids['A'], 0] *= .01
    events[ids['C'], 3] *= .02
    after = score()
    events.fill(0.)
    with np.errstate(divide='raise', invalid='raise'):
        empty = score()
    for name in before:
        if name.startswith('EC' + changed):
            assert not np.allclose(after[name], before[name])
            np.testing.assert_array_equal(empty[name], 0.)
        else:
            np.testing.assert_array_equal(after[name], before[name])
            np.testing.assert_array_equal(empty[name], before[name])


@pytest.mark.parametrize('arity,stats', [(2, ['any2any']), (3, ['any2spe']), (4, ['any2dif'])])
@pytest.mark.parametrize('options', [{}, {'urn_n_site_rates': 'n'}, {'urn_n_site_rates': 'ns'}])
def test_blocked_endpoint_expectations_match_sparse(arity, stats, options):
    g, ids, _, _, _ = _case()
    g.update(subcommand='search', substitution_posterior='joint', substitution_model='GY+F',
             max_arity=arity, output_stats=stats, endpoint_block_size=2,
             instantaneous_codon_rate_matrix=(np.ones((6, 6)) - 6 * np.eye(6)) / 5,
             equilibrium_frequency=np.full(6, 1/6), state_pep=None, state_nsy=None, max_synonymous_size=3,
             nonsyn_state_orders=g['amino_acid_orders'], nonsynonymous_indices=g['synonymous_indices'],
             **options)
    branches = [ids[name] for name in 'ABCD']
    for offset, branch in enumerate(branches):
        g['state_cdn'][branch] = np.roll(np.eye(6), offset, axis=0)
    g['state_cdn'][branches[1], 2] = 0
    g['state_cdn'][branches, -1] = 0
    full = copy.deepcopy(g)
    full.update(cs=True, endpoint_block_size=6)
    cb = pd.DataFrame([branches[:arity]], columns=[f'branch_id_{i+1}' for i in range(arity)])

    def evaluate(context):
        endpoint_io.prepare(context)
        tensors = context['_endpoint_tensors']
        return omega.get_E(cb.copy(), context, tensors['N'], tensors['S'])

    actual, reference = evaluate(g), evaluate(full)
    totals = g['_endpoint_tensors']['S'].event_totals
    assert totals.shape == ((7, 3, 3) if options else (7, 3, 3, 3))
    if not options:
        np.testing.assert_allclose(totals, full['_endpoint_tensors']['S'].to_dense().sum(axis=1), atol=1e-14)
    assert (actual[['ECN' + stats[0], 'ECS' + stats[0]]] > 0).all().all()
    pd.testing.assert_frame_equal(actual, reference, atol=1e-14, rtol=1e-12)


def test_cached_switches_and_effective_provenance(tmp_path):
    g, ids, mask, n, s = _case()
    s[ids['A'], 0] = s[ids['A'], 4]
    s[ids['A'], 4] = 0
    nonsyn, syn = _sparse(n, mask), _sparse(s, mask)
    pairs = np.array([[ids['A'], ids['B']]])
    stats = ['any2any', 'any2spe']
    path = tmp_path / 'urn.json'
    g['_empirical_urn_fit'] = empirical_urn.fit_all_branches(g, nonsyn, syn)
    outputs = []
    for options in ({}, {'urn_n_site_rates': 'n'}, {'urn_estimator': 'pooled'}, {'urn_n_site_rates': 'ns'},
                    {'urn_estimator': 'independent'}):
        g.pop('urn_n_site_rates', None)
        g.pop('urn_estimator', None)
        g.update(options)
        out = empirical_urn.expected_counts(g, pairs, nonsyn, syn, stats)
        outputs.append(out)
        fresh = empirical_urn.expected_counts(dict(g, _empirical_urn_fit=None), pairs, nonsyn, syn, stats)
        for key in fresh:
            np.testing.assert_array_equal(out[key], fresh[key])
        asrv.write_provenance(g, path)
        record = json.loads(path.read_text())['empirical_urn']
        if options.get('urn_estimator') == 'independent' or not options:
            assert record['estimator'] == 'independent'
            assert record['route_exposure_site_rates'] == record['n_site_rates'] == 'n'
            assert record['s_route_exposure_site_rates'] == record['s_site_rates'] == 's'
            assert record['s_route_scope'] == 'within_synonymous_family'
            assert record['uniform_weight'] == 0.
            assert record['s_uniform_weight'] > 0.
        else:
            assert record['estimator'] == 'pooled'
            assert record['n_site_rates'] == options.get('urn_n_site_rates', 'n')
            assert record['route_exposure_site_rates'] == record['s_site_rates'] == 'ns'
            assert 's_uniform_weight' not in record
    for key in outputs[0]:
        np.testing.assert_array_equal(outputs[0][key], outputs[-1][key])
        np.testing.assert_array_equal(outputs[1][key], outputs[2][key])
        assert not np.allclose(outputs[0][key], outputs[1][key])
