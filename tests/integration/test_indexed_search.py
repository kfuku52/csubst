"""Maximum-K clade assignment reuse with a deterministic test scorer."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from csubst import ete, indexed_search as search, runtime


def test_repeated_and_nested_draws_survive_interrupted_mixed_block(tmp_path, monkeypatch):
    tree = ete.PhyloNode('((A,B)X,(C,D)Y,(E,F)Z,G,H,I)R;', format=1)
    ids = {name: i for i, name in enumerate('ABCDEFGHIXYZR')}
    for node in tree.traverse():
        ete.set_prop(node, 'numerical_label', ids[node.name])
        ete.set_prop(node, 'is_fg_T', node.name in 'ABCDEFXYZ')
    groups = [tuple(ids[n] for n in group) for group in ('XAB', 'YCD', 'ZEF')]
    # ECA retains the lexicographic winner of XYZ. BYZ loses A and must
    # be searched. The last four draws have no qualifying combinations.
    schedule = ['XYZ', 'GHI', 'ECA', 'BYZ', 'AEC', 'ZYB', 'GHI', 'IHG', 'IHG', 'GHI']
    config = dict(foreground='fg.tsv', site_index_mode='max_k', fg_clade_permutation=len(schedule)-1,
                  fg_stem_only=False, fg_exclude_wg=True, min_clade_bin_count=1, random_seed=2,
                  cutoff_stat='OCNany2spe,0.5', min_ocn_site_pp=.5, max_arity=3, float_format='%.4f',
                  site_index_resume=True, outdir=str(tmp_path))
    state = dict(tree=tree, target_ids={'T': sum(groups, ())}, fg_dep_ids={'T': groups}, dep_ids=[])
    monkeypatch.setattr(search.randomness, 'generator', lambda seed, mode, name, draw: draw)
    monkeypatch.setattr(search.scan_permutation, 'sample_configuration',
                        lambda plan, draw: (tuple((ids[n],) for n in schedule[draw]), 1))
    monkeypatch.setattr(search.substitution, 'get_reducer_sub_tensor', lambda *a, **kw: SimpleNamespace(num_site=1))
    monkeypatch.setattr(search.substitution, '_get_sparse_cb_projection', lambda *a: csr_matrix(np.ones((13, 1))))
    monkeypatch.setattr(search, '_BATCH', 4)
    monkeypatch.setattr(search, '_CHECKPOINT_INTERVAL', 4)
    scored = []
    interrupt = False

    def score(g, syn, nonsyn, batch, k, minimum):
        if interrupt and g['output_prefix'] == 'split' and len(scored) == 4:
            raise InterruptedError()
        if g['output_prefix'] == 'split' and k == 3 and batch[0][1] == 2:
            scored.extend(key for key, _ in batch)
        rows = [key for key, _ in batch if ids['G'] not in key and ids['H'] not in key]
        frame = pd.DataFrame(rows, columns=[f'branch_id_{i+1}' for i in range(k)])
        frame[search._COUNTS] = 1.
        return frame

    monkeypatch.setattr(search, '_score', score)

    def run(prefix):
        return search.run(runtime.RunContext(dict(config, output_prefix=prefix), state), None, None)

    # One block independently evaluates every assignment with no history.
    reference = run('single')
    monkeypatch.setattr(search, '_DRAWS', 2)
    interrupt = True
    with pytest.raises(InterruptedError):
        run('split')
    interrupt = False
    actual = run('split')
    pd.testing.assert_frame_equal(actual, reference)
    path = tmp_path / 'split_cb_max_k.tsv'
    assert path.read_bytes() == (tmp_path / 'single_cb_max_k.tsv').read_bytes()
    results = pd.read_table(path)
    assert results.arity.tolist() == [3, 0, 3, 3, 3, 3, 0, 0, 0, 0]
    assert results.branches.iloc[2:4].tolist() == ['0,2,4', '1,2,4']
    assert results.stems.iloc[2] == '4,2,0'
    assert actual.p_max_k.iloc[0] == .5
    assert len(scored) == len(set(scored)) == 9
