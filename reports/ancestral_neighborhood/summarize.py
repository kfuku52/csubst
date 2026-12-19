"""Check flattened distance profiles and predictive accuracy on the same held-out pairs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run import MODELS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'structure_prior'))
from distance_summary import continuous, quartiles

HERE = Path(__file__).resolve().parent


def stats(d, band, base, model, full):
    col = base if model == 'none' else base + ':' + model
    e = d[col].to_numpy()
    e0 = d[base].to_numpy()
    s = d['codon_ECS' if base == 'codon' else 'ECSany2spe'].to_numpy()
    y, z = d.OCNany2spe.to_numpy(), d.OCSany2spe.to_numpy()
    assert (e > 0).all() and (s > 0).all()
    n, syn, en, es = [np.bincount(band, weights=v, minlength=4) for v in [y, z, e, s]]
    w = (n / en) / (syn / es)
    delta = np.log(e / e0)
    gain = (y @ delta - (e - e0).sum()) / y.sum()
    odds_gain = (y @ delta - (y + z) @ np.log((e + s) / (e0 + s))) / y.sum()
    row = dict(baseline=base, model=model, pairs=len(d), q1=w[0], q2=w[1], q3=w[2], q4=w[3],
               ratio=w[0] / w[3], log_sd=np.log(w).std(ddof=1), count_gain=gain, odds_gain=odds_gain,
               allocation_gain=d[col + ':allocation'].sum() / y.sum() if model != 'none' else 0.)
    if full:
        row['slope'] = continuous(d.dist_bl.to_numpy(), y, z, e, s)
    return row


def collect(root):
    data = pd.read_table(root / 'adjusted.tsv')
    bands = quartiles(data)
    ref = pd.read_table(HERE.parent / 'structure_prior/distance_summary.tsv')
    rows, drops = [], []
    for subset, d in [('all', data), ('positive_distance', data[data.dist_bl > 0]), ('terminal', data[data.terminal])]:
        for base in ['N', 'NS', 'N_moment', 'codon']:
            for model in ['none', *MODELS]:
                row = stats(d, quartiles(d), base, model, True)
                if model == 'none':
                    previous = ref[(ref.dataset == root.name) & (ref.subset == subset) & (ref.method == base)].iloc[0]
                    keys = ['pairs', 'q1', 'q2', 'q3', 'q4', 'ratio', 'log_sd', 'slope']
                    np.testing.assert_allclose([row[k] for k in keys], previous[keys].astype(float), atol=1e-10, rtol=1e-9)
                    baseline = abs(np.log(row['ratio']))
                row['reduction_pct'] = 100 * (1 - abs(np.log(row['ratio'])) / baseline)
                rows.append(dict(dataset=root.name, subset=subset, **row))
    for block in np.union1d(data.subtree_a, data.subtree_b):
        keep = (data.subtree_a != block) & (data.subtree_b != block)
        for model in ['none', *MODELS]:
            row = stats(data[keep], bands[keep], 'N', model, False)
            drops.append(dict(dataset=root.name, omitted=block, **row))
    return rows, drops


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work
    results = [collect(work / name) for name in ['PGK', 'PEPC']]
    for label, records in zip(['summary', 'deletions'], zip(*results), strict=True):
        pd.DataFrame([row for group in records for row in group]).to_csv(
            work / f'{label}.tsv', sep='\t', index=False, float_format='%.10g')
