"""Independent checks against the CSUBST reducers and saved, unrounded pair results."""
from contextlib import chdir
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import empirical_urn, omega, substitution
from projections import (BASE, DEST, KEY, choose, context, dense, distances, each_context,
                         ledger, overlap, profiles)
from calibration import calibrate
from measure import CAP, component, correct, mapping, measure


def identities():
    graph = np.zeros((9, 9), dtype=int)
    np.fill_diagonal(graph, -1)
    graph[0, 1] = graph[1, 0] = -1
    for k in range(2, 7):
        exact = [c for c in combinations(range(9), k) if not {0, 1}.issubset(c)]
        if k <= 4:
            np.testing.assert_array_equal(choose(graph, k, 0, 0), exact)
        if k > 2:
            sample = set(map(tuple, choose(graph, k, 13, 77)))
            assert len(sample) == 13 and sample.issubset(exact)
    rng = np.random.default_rng(721)
    x, e = rng.random((2, 71, 9))
    x[0, 1] = -1.
    e[:, 2] = 0.
    for slope in [-1., 1.3, 7.]:
        y = e * np.exp(-slope * x)
        old = calibrate(y, e, [x])
        beta, expected = correct(y, e, x)
        np.testing.assert_allclose(beta, np.clip(slope, 0., CAP), atol=1e-8)
        np.testing.assert_allclose(expected, (e * old.factors([x])).sum(axis=1), rtol=1e-6)
    assert correct(np.zeros_like(e), e, x)[0] == 0.
    for method in ['codon', 'empirical_all']:
        definitions = mapping(method)
        atoms = {atom: rng.random(x.shape) for atom in definitions['any2any']}
        values = {name: sum(atoms[a] for a in terms) for name, terms in definitions.items()}
        for stat, value in values.items():
            cell, bad, rows = component({s: values[s] for s in BASE if s in values}, stat)
            assert bad == rows == 0
            np.testing.assert_allclose(cell, value, atol=1e-14)
    assert component({'any2any': e, 'any2spe': e*2}, 'any2dif')[2] == len(x)


def verify(root):
    g, cfg, data, rates, pairs = context(root)
    each = each_context(g)
    graph = ledger(pairs, data.aa_parent[data.aa_rows])
    tensors = g['_endpoint_tensors']
    cases = {}
    for k in range(2, 7):
        ids = choose(graph[0], k, 128, 721 + k)
        if k == 2:
            np.testing.assert_array_equal(ids, pairs[KEY])
        ids = ids[np.linspace(0, len(ids)-1, 17).astype(int)]
        x, dist = distances(ids, graph)
        for row, branches in enumerate(ids):
            edges = np.array([graph[0][a, b] for a, b in combinations(branches, 2)])
            valid = graph[2][edges].all(axis=0)
            site = np.flatnonzero(valid)[0]
            valid[site] = False
            np.testing.assert_allclose(x[row, site], graph[1][edges][:, valid].mean(), atol=1e-14)
            np.testing.assert_allclose(dist[row], graph[3][edges].max())
        assert (dist > 0.).all()
        cases[k] = ids, empirical_urn.expected_counts(cfg, ids, tensors['N'], tensors['S'], DEST)
        for ch in 'NS':
            obs = substitution.get_cb(ids, tensors[ch], g, 'OC'+ch, selected_base_stats=BASE)
            exp = substitution.get_cb_from_expected_reducer(ids, g['_endpoint_reducers'][ch], 'EC'+ch, g,
                                                             selected_base_stats=BASE)
            for stat in BASE:
                cases[k][1]['observed'+ch+stat] = obs['OC'+ch+stat].to_numpy()
                cases[k][1]['codon'+ch+stat] = exp['EC'+ch+stat].to_numpy()
    for method, ch, stat, profile in profiles(g, cfg, data, rates, each):
        p = dense(profile, len(rates.n_rate))
        for k, (ids, counts) in cases.items():
            if method == 'each':
                cb = pd.DataFrame(ids, columns=['branch_id_'+str(i+1) for i in range(k)])
                expected = omega.calc_E_stat(cb, tensors[ch], stat, SN=ch, g=each)
            else:
                expected = counts[('EC' if method == 'empirical_all' else method)+ch+stat]
            np.testing.assert_allclose(overlap(p, ids).sum(axis=1), expected, rtol=1e-8, atol=1e-17,
                                       err_msg=f'{method} {ch} {stat} K={k}')
        if stat == 'any2spe' and method != 'each':
            key = {'observed': 'OC'+ch+stat, 'empirical_all': 'EC'+ch+stat,
                   'codon': 'codon' if ch == 'N' else 'codon_ECS'}[method]
            np.testing.assert_allclose(overlap(p, pairs[KEY].to_numpy()).sum(axis=1), pairs[key],
                                       rtol=1e-9, atol=1e-12)
        print('Verified', method, ch, stat)


if __name__ == '__main__':
    source = Path(sys.argv[1]).resolve()
    identities()
    with TemporaryDirectory() as tmp, chdir(tmp):
        verify(source)
    runs = []
    for matches in (False, True):
        with TemporaryDirectory() as tmp, chdir(tmp):
            df = measure(source, [2, 3, 4], 512, 121, False, matches)
            runs.append(df[df.stat == 'any2spe'].set_index(['method', 'k']).sort_index())
    pd.testing.assert_frame_equal(runs[0][runs[1].columns], runs[1], rtol=1e-11, atol=1e-13)
    print('Identities, estimator and large-run projection checks passed.')
