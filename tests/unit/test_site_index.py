from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from csubst import combination, param, runtime, site_index


def test_restricted_pool_matches_global_and_local_exclusions():
    pool = np.array([2, 5, 9, 10, 11, 15, 16, 17, 18, 22, 27])
    groups = [[1, 5, 11, 17], [9, 10, 18]]
    global_groups = [[2, 10, 15], [5, 27], [16, 22]]
    deps = combination._build_dependency_bitset(global_groups, 28)
    before = deps.copy()
    for k in range(2, 7):
        expected = [row for row in combinations(pool, k)
                    if all(len(set(row).intersection(g)) < 2 for g in groups + global_groups)]
        got = combination._restricted_pool_combinations(pool, k, deps, groups)
        np.testing.assert_array_equal(got, np.array(expected).reshape(-1, k))
    np.testing.assert_array_equal(deps, before)


@pytest.mark.parametrize('python_only', [True, False])
def test_index_draws_match_independent_bruteforce(monkeypatch, python_only):
    if python_only:
        monkeypatch.setattr(combination, 'combination_cy', None)
    rng = np.random.default_rng(452)
    n = 13
    x = np.zeros((n, 4, 5))
    x[:, 0, :2] = rng.choice([.1, .3, .55, .88, 1.], (n, 2))
    x[:, 1, 2] = 1.
    x[1:7, 1, 2] = 0.
    x[:4, :2, 3] = .5  # Two different destinations together reach .5 at K=2.
    x[1:5, 3, 4] = .87
    draws = [(list(range(10)), [(0, 1, 2), (5, 8)]),
             (list(range(2, n)), [(3, 5), (7, 9)]),
             (list(range(n)), [])]
    deps = [set() for _ in range(n)]
    deps[4].add(0)
    deps[10].add(0)
    for pp in (.5, .2, 1.):
        index = site_index.build_index(csr_matrix(x.reshape(n, -1)), 5, range(n), pp, 6)
        block = site_index.DrawBlock(index, draws, deps, 6)
        for k in range(2, 7):
            expected = []
            for ids in combinations(range(n), k):
                if {4, 10}.issubset(ids):
                    continue
                if np.max(np.prod(x[list(ids)], axis=0).sum(axis=0)) < pp:
                    continue
                mask = sum(1 << i for i, (pool, groups) in enumerate(draws)
                           if set(ids).issubset(pool) and all(len(set(ids).intersection(g)) < 2 for g in groups))
                if mask:
                    expected.append((ids, mask))
            assert list(block.candidates(k, 7)) == expected
            if expected:
                cursor = expected[len(expected)//2][0]
                assert list(block.candidates(k, 5, cursor)) == [
                    (ids, mask & 5) for ids, mask in expected if ids > cursor and mask & 5]


@pytest.mark.native
@pytest.mark.requires_cython
def test_native_pages_readonly_and_invalid_dimensions():
    if combination.combination_cy is None:
        pytest.skip('native extensions disabled')
    walk = combination.combination_cy.site_candidate_page
    ids = np.arange(19, dtype=np.int64) * 2
    values = np.ones((len(ids), 1))
    bits = np.full(len(ids), 2**63, dtype=np.uint64)
    graph = np.full(len(ids) * (len(ids) - 1) // 2, 2**63, dtype=np.uint64)
    for arr in (ids, values, bits, graph):
        arr.setflags(write=False)
    cursor = np.empty(0, dtype=np.int64)
    actual = []
    while True:
        rows, hits = walk(ids, values, graph, bits, cursor, 2**63, .5, 4, 113)
        assert (hits == 2**63).all()
        actual.extend(map(tuple, rows.tolist()))
        if len(rows) < 113:
            break
        cursor = rows[-1]
    assert actual == list(combinations(ids, 4))
    with pytest.raises(ValueError, match='dimensions'):
        walk(ids, values, graph[:-1], bits, cursor, 1, .5, 4, 113)


def test_maximum_draws_resume_at_batch_boundary(tmp_path, monkeypatch):
    from csubst import indexed_search as search
    g = runtime.RunContext(dict(site_index_resume=True, outdir=str(tmp_path),
                                output_prefix='test', random_seed=4))
    monkeypatch.setattr(search, '_BATCH', 2)
    monkeypatch.setattr(search, '_CHECKPOINT_INTERVAL', 2)
    keys = [((0, 1, j), 3) for j in range(2, 7)]
    calls = []

    def candidates(k, mask, after):
        if k == 3:
            yield from ((key, mask & bits) for key, bits in keys if key > after)
        else:
            assert mask == 12
            yield (4, 5), 4

    def score(g, syn, nonsyn, batch, k, minimum):
        calls.append(batch[0][0])
        if len(calls) == 2:
            raise InterruptedError()
        frame = pd.DataFrame([key for key, _ in batch], columns=[f'branch_id_{i+1}' for i in range(k)])
        frame[search._COUNTS] = 1.
        frame['omegaCany2spe'] = [50. if k == 2 else (np.inf if key[-1] == 4 else 4.) for key, _ in batch]
        return frame

    monkeypatch.setattr(search, '_score', score)
    block = SimpleNamespace(plans=[(None, None, 3)], candidates=candidates)
    items = [search._Draw((), ((), ()))] * 4
    with pytest.raises(InterruptedError):
        search._max_block(g, None, None, block, items, search._Checkpoint(g), 'X', 0, .5)
    resumed = search._Checkpoint(g)
    search._max_block(g, None, None, block, items, resumed, 'X', 0, .5)
    assert calls.count((0, 1, 2)) == 1
    assert calls.count((0, 1, 4)) == 2
    rows = resumed.state['rows']
    assert [r['arity'] for r in rows] == [3, 3, 2, 0]
    assert rows[0]['branches'] == '0,1,2'
    assert search._summary(rows)['p_max_k'] == .5
    assert search._summary(rows[::-1])['p_max_k'] == 1.
    with pytest.raises(ValueError, match='checkpoint'):
        search._Checkpoint(runtime.RunContext(dict(g.config, random_seed=5)))


def test_maximum_reuse_respects_stems_lineage_partitions_and_missing_winners():
    from csubst.indexed_search import _reuse_draw
    a, b, c, d = (0, 5), (5, 8), (9, 12), (12, 15)
    broad = ((a, b), (c, d))
    narrow = (((1, 3), b), (c, d))
    # Branch IDs are independent of the clades' preorder intervals.
    cache = dict(branch_id_to_index={42: 2, 57: 0, 61: 1}, clade_starts=np.array([11, 3, 1]))
    history = {broad: (0, (42, 57))}
    assert _reuse_draw(history, broad, cache, True) == 0
    assert _reuse_draw(history, narrow, cache, False) == 0
    assert _reuse_draw(history, narrow, cache, True) is None
    assert _reuse_draw({broad: (0, (61, 57))}, narrow, cache, False) is None
    assert _reuse_draw(history, ((a, c), (b, d)), cache, False) is None
    assert _reuse_draw({broad: (0, ())}, narrow, cache, False) == 0
    assert _reuse_draw({narrow: (0, ())}, broad, cache, False) is None


def test_maximum_replay_ties_same_branches_without_relaxing_other_scores():
    from csubst.indexed_search import _summary
    observed = dict(arity=2, branches='12,17', omegaCany2spe=4.)
    rounded = dict(observed, omegaCany2spe=np.nextafter(4., 0.).item())
    different = dict(rounded, branches='12,18')
    summary = _summary([observed, rounded, different])
    assert summary['null_as_extreme'] == 1
    assert summary['p_max_k'] == 2 / 3


@pytest.mark.parametrize('change', [
    dict(min_ocn_site_pp=0), dict(cutoff_stat='omegaCany2spe,2'),
    dict(cutoff_stat='OCNany2spe,0'), dict(site_index_mode='hits', fg_clade_permutation=2),
    dict(site_index_resume=True), dict(pair_posterior='joint'), dict(calibrate_longtail=True),
    dict(output_stat='any2any'), dict(mg_sister=True), dict(pseudocount_enabled=True),
])
def test_index_rejects_unsupported_options(change):
    config = dict(search_strategy='site_index', min_ocn_site_pp=.5, output_stat='any2spe',
                  pair_posterior='separate', cb=True, max_arity=4, cutoff_stat='OCNany2spe,1')
    with pytest.raises(ValueError):
        param._validate_site_index(dict(config, **change))


@pytest.mark.parametrize('data', ['null', '{', '{"state": {}}'])
def test_invalid_checkpoint_is_preserved(data, tmp_path):
    from csubst.indexed_search import _Checkpoint
    g = runtime.RunContext(dict(site_index_resume=True, outdir=str(tmp_path),
                                output_prefix='test', random_seed=4))
    path = tmp_path / 'test_site_index.json'
    path.write_text(data)
    with pytest.raises(ValueError, match='checkpoint'):
        _Checkpoint(g)
    assert path.read_text() == data


def test_checkpoint_restores_urn_methods_and_accepts_old_records(tmp_path):
    from csubst.indexed_search import _Checkpoint
    options = dict(site_index_resume=True, expectation_method='urn', outdir=str(tmp_path),
                   output_prefix='test', random_seed=8)
    g = runtime.RunContext(options.copy())
    checkpoint = _Checkpoint(g)
    g['_urn_expectation_methods']['exact_boundary'] = True
    checkpoint.save()
    restart = runtime.RunContext(options.copy())
    loaded = _Checkpoint(restart)
    assert restart['_urn_expectation_methods'] == {'exact_boundary': True}
    del loaded.state['wallenius_methods']
    loaded.save()
    old = runtime.RunContext(options.copy())
    _Checkpoint(old)
    assert old['_urn_expectation_methods'] == {}


def test_ocs_screen_only_skips_impossible_positive_finite_winners(monkeypatch):
    from csubst import indexed_search as search
    syn = SimpleNamespace(projections={'any2spe': csr_matrix((10, 32), dtype=float)})
    batch = [(key, 1) for key in combinations(range(10), 4)]
    g = dict(site_index_mode='max_k', cutoff_stat='OCNany2spe,0.5|omegaCany2spe,3', float_tol=1.e-9)
    assert search._score(g, syn, None, batch, 4, .5).empty
    assert '_site_index_bound' in g

    def check_scoring(ids, *args, **kwargs):
        assert len(ids) == len(batch)
        raise InterruptedError()

    monkeypatch.setattr(search.param, 'initialize_df_cb_stats', lambda g: None)
    monkeypatch.setattr(search.substitution, 'get_cb', check_scoring)
    for change in (dict(site_index_mode='hits'), dict(cutoff_stat='OCNany2spe,0.5|omegaCany2spe,0')):
        with pytest.raises(InterruptedError):
            search._score(dict(g, **change), syn, None, batch, 4, .5)


@pytest.mark.native
@pytest.mark.requires_cython
def test_site_graph_masks_and_paged_heap():
    native = combination.combination_cy
    if native is None:
        pytest.skip('native extensions disabled')
    high = 1 << 63
    masks = np.array([high | 1] * 4, dtype=np.uint64)
    ids = np.arange(4, dtype=np.int64)
    args = site_index._memberships([{-1}, set(), {-1}, set()],
                                   {0: {0: high}, 1: {0: high, 1: 1}, 3: {1: 1}},
                                   dict(enumerate(masks)))
    expected = [1, 0, high | 1, high | 1, high, high | 1]
    np.testing.assert_array_equal(native.site_edges(ids, masks, *args), np.array(expected, dtype=np.uint64))
    with pytest.raises(IndexError):
        native.site_edges(ids + 1, masks, *args)
    with pytest.raises(ValueError, match='offsets'):
        native.site_edges(ids, masks, args[0] + 100, *args[1:])

    def page(key, mask):
        return np.array([key], dtype=np.int64), np.array([mask], dtype=np.uint64)

    streams = [[], [page([1, 2], 1), page([1, 5], 2)], [page([1, 2], high), page([2, 3], 4)]]
    assert list(native.merge_site_pages(streams, 2)) == [((1, 2), high | 1), ((1, 5), 2), ((2, 3), 4)]
    with pytest.raises(ValueError, match='dimensions'):
        list(native.merge_site_pages(streams, 3))


def test_mixed_site_sizes_and_fallback_resume_after_last_yield(monkeypatch):
    ids = np.arange(12, dtype=np.int64)
    index = ([(ids[:n], np.ones((n, 1))) for n in (9, 12)], .5)
    draws = [(list(range(12)), [])]
    monkeypatch.setattr(site_index, '_MAX_GRAPH_ROWS', 10)
    expected = [(key, 1) for key in combinations(range(12), 3)]
    block = site_index.DrawBlock(index, draws, [set() for _ in ids], 3)
    assert list(block.candidates(3, 1)) == expected
    if block.memberships is None:
        return
    original = combination.combination_cy.merge_site_pages
    warnings = []

    def interrupted(pages, arity):
        for i, result in enumerate(original(pages, arity)):
            if i == 18:
                raise ArithmeticError('interrupted page')
            yield result

    monkeypatch.setattr(combination.combination_cy, 'merge_site_pages', interrupted)
    monkeypatch.setattr(combination, '_warn_cython_fallback', lambda name, exc: warnings.append(name))
    cursor = expected[13][0]
    assert list(block.candidates(3, 1, cursor)) == expected[14:]
    assert warnings == ['merge_site_pages']
