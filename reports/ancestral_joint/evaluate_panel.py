"""Assess neutral-context, bounded and site-conditioned corrections on the same held-out pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit import EFFECTS, KEY, REPORTS, VIEWS
from channels import decompose
from scores import log_change, paired, score

COMPARISONS = [
    ('decay_global+contact', 'decay_global'),
    ('bounded_contact', 'bounded_constant'),
    ('bounded_contact', 'bounded_global'),
    *[(kind + '_contact', control if control == 'none' else kind + '_' + control)
      for kind in ('decay', 'bounded') for control in ('none', 'sequence', 'shuffle')],
    ('decay_contact', 'decay_global'),
    ('decay_global', 'none'),
    ('bounded_global', 'none'),
]
SUBSETS = ('all', 'terminal', 'non_sister')


def selected(frame, subset):
    if subset == 'all':
        return frame
    if subset == 'terminal':
        return frame[frame.terminal]
    if subset == 'non_sister':
        return frame[~frame.sisters]
    raise ValueError(subset)


def components(data, band, method):
    name = 'codon' if method == 'none' else 'codon:' + method
    keys = ['OCNany2spe', 'OCSany2spe', name, 'codon_ECS']
    totals = np.stack([np.bincount(band, weights=data[k], minlength=4) for k in keys], axis=-1)
    n, s, omega = decompose(totals, 0.)
    return dict(n_log=n, s_log=s, omega_log=omega)


def expectation_change(a, b, method):
    """Score new predictions against previous predictions at fixed joint observations."""
    key = 'codon' if method == 'none' else 'codon:' + method
    n, s = (a[k].to_numpy() for k in ['OCNany2spe', 'OCSany2spe'])
    first, last = (frame[key].to_numpy() for frame in (a, b))
    u, v = (frame.codon_ECS.to_numpy() for frame in (a, b))
    n_gain = log_change(n, last, first)
    s_gain = log_change(s, v, u)
    odds = n_gain + s_gain - log_change(n + s, last + v, first + u)
    allocation = b.base_allocation_change.to_numpy().sum()
    if method != 'none':
        allocation += b[key + ':allocation'].to_numpy().sum() - a[key + ':allocation'].to_numpy().sum()
    return dict(n_count=(n_gain - (last - first).sum()) / n.sum() if n.sum() else np.nan,
                s_count=(s_gain - (v - u).sum()) / s.sum() if s.sum() else np.nan,
                odds=odds / n.sum() if n.sum() else np.nan,
                allocation=allocation / n.sum() if n.sum() else np.nan)


def summarize_gene(root):
    data = {view: pd.read_table(root / (view + '.tsv.gz')) for view in VIEWS}
    common = KEY + ['terminal', 'sisters', 'dist_bl', 'fold_a', 'fold_b']
    for view in VIEWS[1:]:
        pd.testing.assert_frame_equal(data[VIEWS[0]][common], data[view][common], check_exact=True)
    for i, keys in [(0, ['codon', 'codon_ECS']), (1, ['OCNany2spe', 'OCSany2spe'])]:
        pd.testing.assert_frame_equal(data[VIEWS[i]][keys], data[VIEWS[i+1]][keys], check_exact=True)
    statistics, changes = [], []
    for subset in SUBSETS:
        block = {view: selected(frame, subset) for view, frame in data.items()}
        distance = block['separate'].dist_bl.to_numpy()
        band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)
        for method in ['none', *EFFECTS]:
            for view, table in block.items():
                obs = score(table, band, 'codon', method)
                trend = components(table, band, method)
                np.testing.assert_allclose(obs['abs_log_ratio'], abs(trend['omega_log']), atol=1.e-11, rtol=1.e-10)
                statistics.append(dict(dataset=root.name, view=view, subset=subset, **obs, **trend))
            gains = expectation_change(block['joint_observed'], block['joint_both'], method)
            changes.append(dict(dataset=root.name, subset=subset, model=method, **gains))
    return statistics, changes


def describe(frame, by, metrics, draws=10000):
    genes = sorted(frame.dataset.unique())
    sample = np.random.default_rng(91183).integers(len(genes), size=(draws, len(genes)))
    for key, group in frame.groupby(by):
        ordered = group.set_index('dataset').loc[genes]
        for metric in metrics:
            values = ordered[metric].to_numpy()
            valid = np.isfinite(values)
            if valid.any():
                y = values[valid]
                average, median = y.mean(), np.median(y)
                if len(genes) > 1:
                    sums = np.where(valid, values, 0.)[sample].sum(axis=1)
                    n = valid[sample].sum(axis=1)
                    low, high = np.quantile(sums[n > 0] / n[n > 0], [.025, .975])
                else:
                    low = high = np.nan
            else:
                average = median = low = high = np.nan
            yield dict(zip(by, key, strict=True)) | dict(metric=metric, genes=valid.sum(), undefined=(~valid).sum(),
                                                         positive=(values[valid] > 0).sum(), mean=average,
                                                         median=median, low=low, high=high)


def summarize(root, out, controls=False):
    table = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    genes = ['PGK', 'PEPC'] if controls else list(table[table.status == 'included'].gene)
    records, scores = [], []
    for gene in genes:
        details, differences = summarize_gene(root / gene)
        records.extend(details)
        scores.extend(differences)
    frame = pd.DataFrame(records)
    changes = pd.DataFrame(scores)
    tables = dict(genes=frame, expectation_genes=changes)
    if not controls:
        rows = []
        for view, part in frame.groupby('view'):
            rows.extend(dict(view=view, **row) for row in paired(part, contrasts=COMPARISONS, baselines=['codon']))
        tables['contrasts'] = pd.DataFrame(rows)
        tables['expectation'] = pd.DataFrame(describe(changes, ['subset', 'model'],
                                                      ['n_count', 's_count', 'odds', 'allocation']))
        tables['trends'] = pd.DataFrame(describe(frame, ['view', 'subset', 'model'],
                                                 ['n_log', 's_log', 'omega_log', 'abs_log_ratio']))
    out.mkdir()
    for name, dataset in tables.items():
        dataset.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(dataset), 'rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    summarize(args.work, args.out, args.controls)
