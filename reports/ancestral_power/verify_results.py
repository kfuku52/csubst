"""Cross-check all reported decisions in log space and audit realized increases."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiment import CAL, TEST


def table(folder, name):
    return pd.read_table(folder / (name+'.tsv'), keep_default_na=False)


def validate(inputs, results):
    data = pd.concat([pd.read_table(f, keep_default_na=False) for f in sorted(inputs.glob('*.tsv'))],
                     ignore_index=True)
    frames = {key: g.sort_values('index') for key, g in data.groupby(['method', 'k', 'focus'])}
    reported = table(results, 'power')
    realized = []
    for cell in reported.itertuples():
        rows = frames[cell.method, cell.k, cell.focus]
        a = cell.alpha
        score = (np.log(rows.on+a)-np.log(rows[cell.variant]+a))-(np.log(rows.os+a)-np.log(rows.es+a))
        threshold = np.sort(score[rows['index'] < CAL])[-100]
        np.testing.assert_allclose(threshold, np.log(cell.threshold), atol=1.e-9, rtol=0.)
        val = rows['index'] >= CAL
        selected = val & (rows.scenario == cell.scenario)
        hits = score[selected].to_numpy() > threshold
        assert len(hits) == TEST and hits.sum() == cell.detected
        if cell.scenario != 'null' and a == 0. and cell.variant in ('en', 'ordinary', 'combined'):
            null = val & (rows.scenario == 'null')
            gain = rows.loc[selected, 'true_n'].to_numpy() - rows.loc[null, 'true_n'].to_numpy()
            assert gain.min() >= 0 and gain.max() > 0
            realized.append(dict(method=cell.method, k=cell.k, focus=cell.focus, scenario=cell.scenario,
                                 variant=cell.variant, n=(gain > 0).sum(), detected=hits[gain > 0].sum(),
                                 rate=hits[gain > 0].mean()))
    for cell in table(results, 'design_mean').itertuples():
        mask = ((reported.scenario != 'null') & (reported.method == cell.method)
                & (reported.k == cell.k) & (reported.alpha == cell.alpha))
        v = reported[mask]
        diff = v[v.variant == cell.a].detected.mean()-v[v.variant == cell.b].detected.mean()
        np.testing.assert_allclose(diff/TEST, cell.change, atol=1.e-10, rtol=0.)
    pd.DataFrame(realized).to_csv(results/'realized.tsv', sep='\t', index=False, mode='x', float_format='%.10g')
    print(results.name, len(reported), 'cells verified')
    keys = ['index', 'focus', 'scenario', 'method', 'k']
    return data.sort_values(keys)[keys+['true_s', 'nsite']].reset_index(drop=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    ordinary = validate(root/'data', root/'independent')
    correlated = validate(root/'background', root/'correlated')
    pd.testing.assert_frame_equal(ordinary, correlated)
    print('Verified shared opportunities and true synonymous matches.')
