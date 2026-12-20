"""Check site projections, empirical urn totals and calibration against independent code paths."""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

from csubst import endpoint_io, empirical_urn, ete
from model import BRANCHES, FOCAL, SITES, TIPS, Tree
from experiment import SEED, score, block
from drift import Drift
from detection import B, CAL, CUT, LEVEL, test
from influence import moments
from projections import overlap


def newick(i):
    subtree = '' if i >= 15 else f'({newick(2*i+1)},{newick(2*i+2)})'
    return subtree + str(i)


def check_full(tree, states):
    profiles, features = tree.infer(states)
    tips = {i: np.eye(61)[states[i]] for i in TIPS}
    root = ete.PhyloNode(newick(0)+';', format=1)
    for node in root.traverse():
        ete.set_prop(node, 'numerical_label', int(node.name))
    state = np.zeros((31, SITES, 61))
    cfg = dict(tree.cfg, tree=root, state_cdn=state)
    tensors = {}
    for ch, shape in [('N', (20, 20)), ('S', (20, 6))]:
        tensors[ch] = SimpleNamespace(eligible=np.broadcast_to((np.arange(31) >= 3)[:, None], (31, SITES)),
                                      branch_site=np.zeros((31, SITES)), event_totals=np.zeros((31, *shape)))
    for rec in tree.model.iter_blocks(tips, block_size=61, predictive=True):
        sl = slice(rec.start, rec.stop)
        b = rec.child
        state[b, sl] = rec.node
        if b < 3:
            continue
        for name, raw in [('observed', rec.joint), ('codon', rec.predictive)]:
            for ch in 'NS':
                detail = endpoint_io._events(raw, ch, cfg, tree.map)
                projected = detail.sum(axis=2).reshape(len(detail), -1).T
                np.testing.assert_allclose(profiles[name][ch][b, :, sl], projected, rtol=1e-10, atol=1e-13)
                if name == 'observed':
                    t = tensors[ch]
                    t.branch_site[b, sl] = detail.sum(axis=(1, 2, 3))
                    t.event_totals[b] += detail.sum(axis=(0, 1) if ch == 'N' else (0, 2))
    for k, ids in tree.ids.items():
        direct = empirical_urn.expected_counts(cfg, ids, tensors['N'], tensors['S'], ['any2spe'])
        for ch in 'NS':
            p = profiles['empirical_all'][ch]
            projected = overlap(p, ids).sum(axis=1)
            np.testing.assert_allclose(projected, direct['EC'+ch+'any2spe'], rtol=2e-6, atol=1e-12)
        branch_ids = ids[::53]
        parent = (state[tree.parents] @ tree.map)[branch_ids]
        tv = sum(np.abs(parent[:, a]-parent[:, b]).sum(axis=-1) / 2.
                 for a in range(k) for b in range(a)) / (k*(k-1)/2)
        np.testing.assert_allclose((tv.sum(axis=1, keepdims=True)-tv)/(SITES-1), features[k][::53], atol=1e-12)
    rows, _ = score(tree, states, FOCAL, [])
    for k, ids in tree.ids.items():
        y = overlap(profiles['observed']['N'], ids)
        for name in ['codon', 'empirical_all']:
            e = overlap(profiles[name]['N'], ids)
            bands = tree.focal['near', k].astype(int) + tree.focal['far', k].astype(int)*2
            # Count pairs shared by the two foregrounds in both totals.
            curve = moments(ids, y, e, features[k], bands)
            for mode, column in [('ordinary', 'beta'), ('combined', 'robust_beta')]:
                slope = curve.fit(mode)['beta']
                ec = curve.expect(slope)
                for row in rows:
                    if row['k'] == k and row['method'] == name:
                        predicted = ec[3] + ec[1 if row['focus'] == 'near' else 2]
                        np.testing.assert_allclose(row[column], slope, atol=1e-8, rtol=1e-8)
                        np.testing.assert_allclose(row[mode], predicted, rtol=1e-9)
    print('Full joint and predictive profiles, empirical urn and fitted counts agree.')


def ranks():
    rng = np.random.default_rng(71)
    cal = rng.permutation(CAL).astype(float)
    cases = np.array([[0., CUT, CUT+1., CAL], [0., CUT, CUT+1., CAL]])
    a = np.broadcast_to(np.arange(CAL), (B, CAL))
    v = np.broadcast_to(np.arange(4), (B, 4))
    cutoff, hit, boot = test(cal, cases, a, v)
    assert cutoff == CUT
    np.testing.assert_array_equal(hit, [[False, False, True, True]]*2)
    np.testing.assert_array_equal(boot, np.full_like(boot, .5))


def replay(tree, folder, index):
    import pandas as pd
    from pathlib import Path
    expected = pd.read_table(Path(folder) / f'{index}.tsv', keep_default_na=False)
    actual = pd.DataFrame(block(tree, index))
    pd.testing.assert_frame_equal(expected[expected['index'] == index].reset_index(drop=True), actual,
                                  check_dtype=False, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    import sys
    ranks()
    tree = Tree()
    drift = Drift()
    assert (CAL-CUT)/(CAL+1) == LEVEL
    for i in (0, 1999, 2629, 2647, 2671):
        seed = np.random.SeedSequence([SEED, i]).spawn(3)[0]
        original, rates = tree.simulate(seed)
        coupled, sim_rates = drift.simulate(seed)
        np.testing.assert_array_equal(rates, sim_rates)
        np.testing.assert_array_equal(original[:15], coupled[:15])
        n, s = tree.events(original)
        assert not n[0].any() and not s[0].any()
        np.testing.assert_array_equal((n, s), drift.events(coupled))
    for b in BRANCHES:
        for c, rate in enumerate(tree.model.rates):
            expected = expm(tree.model.q*tree.lengths[b]*rate)
            np.testing.assert_allclose(tree.ps[b-1, c], expected, atol=1.e-12)
    for i in range(20):
        states, classes = tree.simulate(628700+i)
        if i == 0:
            check_full(tree, states)
        for key, focus in FOCAL.items():
            for scenario, alt, sites in tree.alternatives(states, classes, key, 728700+i):
                changed = (states != alt)
                assert np.isin(np.flatnonzero(changed.any(axis=1)), focus).all()
                assert np.isin(np.flatnonzero(changed.any(axis=0)), sites).all()
                for k in [2, 3]:
                    before, s0 = tree.truth(states, key, k)
                    after, s1 = tree.truth(alt, key, k)
                    assert after >= before and s0 == s1
                if i == 1 and scenario == 'three' and key == 'near':
                    check_full(tree, alt)
    print('Transition, paired-alternative and truth checks passed.')
    if len(sys.argv) > 1:
        replay(tree, sys.argv[1], 0)
        replay(tree, sys.argv[1], 1999)
        replay(drift, sys.argv[2], 2599)
        print('Initial batches agree with replays.')
