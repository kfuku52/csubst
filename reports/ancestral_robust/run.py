"""Run one retained fit in a temporary analysis directory."""
from contextlib import chdir
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd

from influence import MODES, moments

PREVIOUS = Path(__file__).resolve().parents[1] / 'ancestral_arity'
sys.path.insert(0, str(PREVIOUS))
from projections import choose, context, dense, distances, ledger, overlap, urn_profiles  # noqa: E402


def benchmark_rows(root):
    table = pd.read_table(PREVIOUS / 'by_gene.tsv')
    panels = ['validation', 'confirmation', 'triples', 'exhaustive']
    selected = table[(table.gene == root.name) & (table.stat == 'any2spe') & table.panel.isin(panels)
                     & (table.method != 'each')]
    selected = selected[selected.k == np.where(selected.panel.isin(panels[:2]), 2, 3)]
    assert len(selected) == 4 and not selected.duplicated(['method', 'k']).any()
    return selected.set_index(['method', 'k'])


def inputs(root):
    g, cfg, data, rates, pairs = context(root)
    graph = ledger(pairs, data.aa_parent[data.aa_rows])
    n = len(rates.n_rate)
    observed = dense(g['_endpoint_tensors']['N'].project('any2spe'), n)
    codon = dense(g['_endpoint_reducers']['N']['projections']['any2spe'], n)
    urn = urn_profiles(cfg, data, cfg['_asrv_training_ids'], rates.n_rate)
    return graph, observed, {'codon': codon, 'empirical_all': dense(urn.transpose(0, 2, 1), n)}


def features(graph, ids):
    x = np.empty((len(ids), graph[1].shape[1]))
    path = np.empty(len(ids))
    for start in range(0, len(ids), 4096):
        sl = slice(start, start+4096)
        x[sl], path[sl] = distances(ids[sl], graph)
    bands = np.searchsorted(np.quantile(path, [.25, .5, .75]), path)
    return x, bands


def analyse(root):
    start = monotonic()
    ref = benchmark_rows(root)
    graph, observed, predictions = inputs(root)
    records, slopes = [], {}
    for k in (2, 3):
        ids = choose(graph[0], k, 0, 0)
        x, bands = features(graph, ids)
        y = overlap(observed, ids)
        for method, p in predictions.items():
            target = ref.loc[method, k]
            assert len(ids) == target.combos
            e = overlap(p, ids)
            np.testing.assert_allclose([y.sum(), e.sum()], [target.on, target.en], rtol=1.e-10)
            curve = moments(ids, y, e, x, bands)
            del e
            print(root.name, k, method, 'moments', round(monotonic()-start, 2), flush=True)
            for mode in MODES:
                row = curve.fit(mode)
                beta = row['beta']
                if k == 2:
                    slopes[method, mode] = beta
                result = curve.contrast(target.raw, beta)
                pair = curve.contrast(target.raw, slopes[method, mode])
                if mode == 'ordinary':
                    np.testing.assert_allclose([beta, result], [target.beta, target.direct], rtol=1.e-8, atol=1.e-8)
                    if k == 3:
                        np.testing.assert_allclose(pair, target.pair, rtol=1.e-8, atol=1.e-8)
                records.append(dict(gene=root.name, k=k, method=method, mode=mode, combos=len(ids),
                                    mass=target.min_mass, raw=target.raw, contrast=result, pair=pair,
                                    top_site=curve.site+1, top_branch=curve.labels[curve.branch], **row))
            print(root.name, k, method, 'fits', round(monotonic()-start, 2), flush=True)
        del x, y
    return pd.DataFrame(records)


if __name__ == '__main__':
    root, output = (Path(a).resolve() for a in sys.argv[1:])
    with TemporaryDirectory() as tmp, chdir(tmp):
        analyse(root).to_csv(output, sep='\t', index=False, mode='x', float_format='%.12g')
