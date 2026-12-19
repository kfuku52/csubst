"""Create a common set of matched contrasts from the archived structure comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1]
PANELS = ['enzymes', 'replication', 'taxa']
BASES = ['empirical_all', 'codon']
BANDS = ['q1', 'q2', 'q3', 'q4']
PERFORMANCE = ['count_gain', 'odds_gain', 'allocation_gain']
COMMON = ['pairs', 'observed_n', 'observed_s', 'expected_s']
FIELDS = ['dataset', 'baseline', 'model', *COMMON, 'expected_n', *BANDS, 'abs_log_ratio', *PERFORMANCE]
ESTIMATORS = {'none': 'raw', 'decay_contact': 'contact', 'decay_global': 'global',
              'decay_global+contact': 'combined'}
CONTROL = {'twice': 'twice', 'common_contact': 'capped', 'fixed_contact': 'fixed_slope',
           'common_sequence': 'capped_sequence', 'common_shuffle': 'capped_shuffle'}
SITE = ['VA', 'VAP', 'VAS', 'wide_VA', 'wide_VAP', 'spline_VA', 'spline_VAP', 'split_VA', 'split_VAP',
        'pair_VA', 'pair_VAP', 'pair_VAS']
TESTS = [('contact', 'raw'), ('global', 'raw'), ('combined', 'raw'), ('combined', 'global'),
         ('capped', 'global'), ('fixed_slope', 'global'), ('twice', 'global'), ('capped', 'capped_sequence'),
         ('capped', 'capped_shuffle'), ('VAP', 'global'), ('VAP', 'VA'), ('VAP', 'VAS'),
         ('wide_VAP', 'wide_VA'), ('spline_VAP', 'spline_VA'), ('split_VAP', 'split_VA'),
         ('pair_VA', 'global'), ('pair_VAP', 'global'), ('pair_VAP', 'pair_VA'), ('pair_VAP', 'pair_VAS'),
         ('pair_VAP', 'VAP')]


def aligned(frame, name, genes, baseline):
    rows = frame[(frame.model == name) & (frame.baseline == baseline)].set_index('dataset')
    if not rows.index.is_unique or set(rows.index) != set(genes):
        raise ValueError(f'Unexpected sample for {name} {baseline}')
    return rows.loc[genes].copy()


def panel_data(panel, composition, replication=None):
    root = REPORTS / ('ancestral_' + panel)
    manifest = pd.read_table(root / 'manifest.tsv')
    genes = sorted(manifest.loc[manifest.status == 'included', 'gene'])
    if panel == 'enzymes':
        data = pd.read_table(root / 'precision_genes.tsv')
        slopes = pd.read_table(root / 'slopes_genes.tsv')
        slopes = slopes[slopes.subset == 'non_sister']
    else:
        source = (replication if (panel == 'replication' and replication is not None) else root) / 'genes.tsv'
        data = pd.read_table(source)
        data = data[data.panel == ('proteins' if panel == 'replication' else 'other')]
        slopes = data[data.subset == 'slopes']
    regular = data[data.subset == 'non_sister']
    site = composition[composition.panel == panel]
    groups = []
    for label in BASES:
        anchor = aligned(regular, 'decay_global', genes, label)
        for block, method in [(slopes, 'global'), (site, 'none')]:
            check = aligned(block, method, genes, label)
            cols = [*COMMON, 'expected_n', *BANDS, 'abs_log_ratio']
            np.testing.assert_allclose(anchor[cols], check[cols], atol=1.e-12, rtol=1.e-9, equal_nan=True)
        for source, methods in [(regular, ESTIMATORS), (slopes, CONTROL), (site, {k: k for k in SITE})]:
            for key, title in methods.items():
                series = aligned(source, key, genes, label)
                np.testing.assert_allclose(series[COMMON], anchor[COMMON], atol=1.e-12, rtol=1.e-9)
                if source is site:
                    # These reported gains are relative to global decay.
                    # Add log-score differences to put them on the raw scale.
                    series[PERFORMANCE] = series[PERFORMANCE] + anchor[PERFORMANCE]
                groups.append(series.reset_index()[FIELDS].assign(panel=panel, model=title))
    table = pd.concat(groups, ignore_index=True)
    q = table[BANDS].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0)
    np.testing.assert_allclose(np.abs(logs[:, 0] - logs[:, -1]), table.abs_log_ratio,
                               rtol=1.e-9, atol=1.e-9, equal_nan=True)
    table['profile_rms'] = np.std(logs, axis=1)
    table['signed_log_ratio'] = logs[:, 0] - logs[:, -1]
    return table


def contrasts(data, draws=10000):
    for (panel, label), frame in data.groupby(['panel', 'baseline'], sort=False):
        genes = sorted(frame.dataset.unique())
        ids = np.random.default_rng(91183).integers(len(genes), size=(draws, len(genes)))
        blocks = {key: group.set_index('dataset').loc[genes] for key, group in frame.groupby('model')}
        for model, control in TESTS:
            for metric in ['abs_log_ratio', 'profile_rms', *PERFORMANCE]:
                a, b = (blocks[k][metric].to_numpy() for k in [model, control])
                diff = (a - b) * (1. if metric in PERFORMANCE else -1.)
                good = np.isfinite(diff)
                n = good[ids].sum(axis=1)
                values = np.where(good, diff, 0.)[ids].sum(axis=1)
                count = good.sum()
                means = values[n > 0] / n[n > 0]
                lo, hi = np.quantile(means, [.025, .975]) if len(means) else (np.nan, np.nan)
                yield dict(panel=panel, baseline=label, model=model, control=control, metric=metric, genes=count,
                           undefined=len(genes)-count, wins=(diff > 0.).sum(),
                           before=np.mean(b[good]) if count else np.nan, after=np.mean(a[good]) if count else np.nan,
                           gain=np.mean(diff[good]) if count else np.nan, low=lo, high=hi)


def write(args):
    composition = pd.read_table(args.composition / 'genes.tsv')
    data = pd.concat([panel_data(p, composition, args.replication) for p in args.panels], ignore_index=True)
    tests = pd.DataFrame(contrasts(data))
    args.out.mkdir()
    for name, frame in [('profiles', data), ('effects', tests)]:
        frame.to_csv(args.out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(frame), 'records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--composition', type=Path, default=REPORTS / 'ancestral_composition')
    parser.add_argument('--replication', type=Path)
    parser.add_argument('--panels', nargs='+', choices=PANELS, default=PANELS)
    write(parser.parse_args())
