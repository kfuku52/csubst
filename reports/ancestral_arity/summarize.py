"""Audit paired panels and report equal-gene summaries, keeping repeat fits separate."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'ancestral_structure'
PANELS = {'validation': 'validation', 'confirmation': 'confirmation', 'other': 'validation/nonmammals',
          'exhaustive': 'confirmation', 'complete': 'validation/nonmammals', 'examples': None,
          'triples': 'validation'}
KEY = ['gene', 'method', 'stat', 'k']


def read(root):
    datasets = []
    for name, folder in PANELS.items():
        genes = {'PGK', 'PEPC'} if folder is None else set(pd.read_table(BASE / folder / 'quality.tsv').gene)
        assert {p.stem for p in (root / name).glob('*.tsv')} == genes
        for gene in sorted(genes):
            t = pd.read_table(root / name / (gene+'.tsv'))
            assert set(t.gene) == {gene}
            assert not t.duplicated(KEY).any()
            sizes = {'codon': 9, 'empirical_all': 3}
            if name == 'confirmation':
                sizes['each'] = 9
            if name == 'triples':
                sizes = {'codon': 1, 'empirical_all': 1}
                assert set(t.stat) == {'any2spe'}
            last = 3 if name in ('exhaustive', 'complete', 'triples') else 6
            assert set(t.k) == set(range(2, last+1))
            for k, chunk in t.groupby('k'):
                assert chunk.method.value_counts().to_dict() == sizes
                assert chunk.combos.nunique() == 1
                if last == 6 and k > 2:
                    assert chunk.combos.iloc[0] == 4096
            if name != 'triples':
                assert t.loc[t.method != 'each', ['bad_n', 'bad_s']].eq(0).all().all()
            assert not np.isinf(t.select_dtypes('number')).any().any()
            datasets.append(t.assign(panel=name))
    results = pd.concat(datasets, ignore_index=True)
    repeated = {'exhaustive': 'confirmation', 'complete': 'other', 'triples': 'validation'}
    for large, sample in repeated.items():
        full = results[(results.panel == large) & (results.k == 2)].set_index(KEY)
        short = results[(results.panel == sample) & (results.k == 2)].set_index(KEY).loc[full.index]
        cols = ['beta', 'raw', 'direct'] + ([] if large == 'triples' else ['joined'])
        np.testing.assert_allclose(full[cols], short[cols], rtol=1e-8, atol=1e-10)
    extra = []
    for name, last in [('PGK', 4), ('PEPC', 3), ('PEPC4', 4)]:
        data = pd.read_table(root / 'large' / (name+'.tsv'))
        assert set(data.k) == ({2, 4} if name == 'PEPC4' else set(range(2, last+1)))
        assert len(data) == 2*data.k.nunique() and not data.duplicated(KEY).any()
        pairs = data[data.k == 2].set_index(KEY)
        ref = results[results.panel == 'examples'].set_index(KEY).loc[pairs.index]
        np.testing.assert_allclose(ref[['beta', 'direct', 'raw']], pairs[['beta', 'direct', 'raw']], rtol=1e-9)
        extra.append(data[data.k > 2].assign(panel='wide' if name == 'PEPC4' else 'all_examples'))
    result = pd.concat([results, *extra], ignore_index=True)
    assert not result.duplicated(['panel', *KEY]).any()
    return result.sort_values(['panel', *KEY])


def summarize(data):
    groups = data[~data.panel.isin(['all_examples', 'examples', 'wide'])].copy()
    groups.loc[groups.panel.isin(['confirmation', 'validation']), 'panel'] = 'mammals'
    full = groups[groups.panel.isin(['exhaustive', 'triples']) & (groups.stat == 'any2spe') & (groups.k == 3)]
    assert len(full) == 86
    groups = pd.concat([groups[groups.panel != 'triples'], full.assign(panel='all_mammals', joined=np.nan)])
    assert not groups.duplicated(['panel', *KEY]).any()
    rng = np.random.default_rng(90107)
    for (panel, k, model, stat), t in groups.groupby(['panel', 'k', 'method', 'stat']):
        valid = t[t.raw.notna()].sort_values('gene')
        row = dict(panel=panel, k=k, method=model, stat=stat, genes=len(t), valid=len(valid),
                   bad_cells=((t.bad_n + t.bad_s) > 0).sum(), bad_rows=((t.rows_n + t.rows_s) > 0).sum(),
                   mass1=(valid.min_mass >= 1).sum(), mass5=(valid.min_mass >= 5).sum(),
                   zero=(valid.beta == 0).sum(), cap=np.isclose(valid.beta, np.log(100.)).sum())
        if len(valid):
            diff = valid.raw.abs() - valid.direct.abs()
            low, high = np.quantile(rng.choice(diff.to_numpy(), size=(10000, len(valid))).mean(axis=1),
                                    [.025, .975])
            row.update(near_high=(valid.raw > 0).sum(), wins=(diff > 1e-10).sum(), losses=(diff < -1e-10).sum(),
                       raw_abs=valid.raw.abs().mean(), direct_abs=valid.direct.abs().mean(),
                       gain=diff.mean(), low=low, high=high, median_gain=diff.median(),
                       gain_mass1=diff[valid.min_mass >= 1].mean(),
                       gain_mass5=diff[valid.min_mass >= 5].mean(),
                       sd_gain=(valid.raw_sd - valid.direct_sd).mean(),
                       joined_gain=(valid.raw.abs() - valid.joined.abs()).mean(),
                       pair_gain=(valid.raw.abs() - valid.pair.abs()).mean(),
                       split_error=valid.split_error.mean())
            if panel == 'all_mammals':
                sample = groups[(groups.panel == 'mammals') & (groups.method == model)
                                & (groups.k == k) & (groups.stat == stat)].set_index('gene').loc[valid.gene]
                a, b = sample.beta.to_numpy(), valid.beta.to_numpy()
                row['opposite_bounds'] = ((np.isclose(a, np.log(100.)) & (b == 0.))
                                          | (np.isclose(b, np.log(100.)) & (a == 0.))).sum()
                change = valid.pair.abs() - valid.direct.abs()
                draws = np.random.default_rng(5813).choice(change.to_numpy(), size=(10000, len(valid)))
                row['refit_low'], row['refit_high'] = np.quantile(draws.mean(axis=1), [.025, .975])
        yield row


if __name__ == '__main__':
    source, out = map(Path, sys.argv[1:])
    table = read(source)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [('by_gene', table), ('summary', pd.DataFrame(summarize(table)))]:
        df.to_csv(out / (name+'.tsv'), sep='\t', index=False, float_format='%.12g', na_rep='NA', mode='x')
        print(name, len(df))
