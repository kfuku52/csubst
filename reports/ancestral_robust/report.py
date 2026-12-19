"""Paired gene-level summaries of coefficient stability and distance contrasts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from influence import CAP, MODES

KEYS = ['k', 'method', 'gene', 'mode']
PREVIOUS = Path(__file__).resolve().parents[1] / 'ancestral_arity'


def read(root):
    def panel(name):
        return pd.concat([pd.read_table(p) for p in sorted((root/name).glob('*.tsv'))], ignore_index=True)

    t = panel('results').merge(panel('lin'), on=KEYS, how='outer', validate='one_to_one')
    old = pd.read_table(PREVIOUS / 'by_gene.tsv')
    genes = sorted(set(old[old.panel.isin(['confirmation', 'validation'])].gene))
    expected = pd.MultiIndex.from_product([[2, 3], ['codon', 'empirical_all'], genes, sorted(MODES)], names=KEYS)
    assert len(genes) == 43 and t.set_index(KEYS).sort_index().index.equals(expected)
    assert np.isfinite(t.select_dtypes('number').to_numpy()).all()
    assert t.beta.between(0., CAP+1e-10).all()
    assert t.groupby(['k', 'method', 'gene']).combos.nunique().eq(1).all()
    assert t[t['mode'] == 'ordinary'].groupby(['k', 'method']).combos.sum().to_list() == [
        193714, 193714, 5334216, 5334216]
    t['edge'] = ((t.beta == 0.) | np.isclose(t.beta, CAP, rtol=0., atol=1e-10)).astype(int)
    for name in ['site', 'branch']:
        t[name+'_change'] = np.maximum((t[name+'_lo'] - t.beta).abs(), (t[name+'_hi'] - t.beta).abs())
        t[name+'_top_change'] = (t['top_'+name+'_beta'] - t.beta).abs()
        stable = t[~t['mode'].isin(['branch', 'combined'])]
        assert (stable[name+'_change'] + 1e-8 >= stable[name+'_top_change']).all()
    t['D'] = t.contrast.abs()
    t['D_pair'] = t.pair.abs()
    t['D_raw'] = t.raw.abs()
    return t.sort_values(KEYS)


def summarize(t):
    measures = ['D_raw', 'D', 'D_pair', 'site_change', 'branch_change', 'site_top_change',
                'branch_top_change', 'site_share', 'branch_share', 'effective_sites', 'step_site', 'step_branch']
    for (k, method), block in t.groupby(['k', 'method']):
        base = block[block['mode'] == 'ordinary'].set_index('gene').sort_index()
        samples = np.random.default_rng(42681).integers(0, len(base), size=(10000, len(base)))
        for mode in MODES:
            g = block[block['mode'] == mode].set_index('gene').loc[base.index]
            supported = g.mass >= 1.
            summary = dict(k=k, method=method, mode=mode, n=len(g), boundary=g.edge.sum(), mass1=supported.sum())
            for metric in measures:
                summary[metric] = g[metric].mean()
            for metric in ['D', 'site_change', 'branch_change', 'step_site', 'step_branch']:
                summary[metric+'_median'] = g[metric].median()
                summary[metric+'_mass1'] = g.loc[supported, metric].mean()
                # Positive gain denotes a reduction in the value of the metric.
                gain = (base[metric] - g[metric]).to_numpy()
                summary[metric+'_gain'] = gain.mean()
                summary[metric+'_lo'], summary[metric+'_hi'] = np.quantile(gain[samples].mean(axis=1), [.025, .975])
                summary[metric+'_better'] = (gain > 1.e-8).sum()
                summary[metric+'_worse'] = (gain < -1.e-8).sum()
            yield summary


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    data = read(source)
    output.mkdir(exist_ok=True)
    for name, frame in [('by_gene', data), ('summary', pd.DataFrame(summarize(data)))]:
        frame.to_csv(output/(name+'.tsv'), sep='\t', index=False, mode='x', float_format='%.12g')
        print(name, len(frame))
