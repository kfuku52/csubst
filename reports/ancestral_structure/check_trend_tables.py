"""Check the continuous results against prior quartiles and direct whole-gene resampling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from distance_inputs import BASES, COHORTS, MODELS, SUPPLEMENT, reference
from evaluate_trend import METRICS, TESTS
from fit_varying import HERE

KEY = ['panel', 'baseline', 'floor', 'model', 'control', 'metric']
CHECK = ['before', 'after', 'gain', 'low', 'high']
DIRECT = [('contact', 'raw'), ('capped', 'global'), ('pair_VAP', 'pair_VA')]


def numeric(x):
    return float(x) if x != 'NA' else np.nan


def previous(effects):
    original = pd.concat([pd.read_table(HERE / 'summary_effects.tsv').assign(floor=0),
                          pd.read_table(HERE / 'summary_floors.tsv')], ignore_index=True)
    original = original[original.metric.isin(['abs_log_ratio', 'profile_rms'])].set_index(KEY)
    extra = pd.read_table(HERE / 'validation/nonmammals/effects.tsv')
    extra = extra[(extra.panel == SUPPLEMENT) & extra.metric.isin(['abs_log_ratio', 'profile_rms'])
                  & extra.subset.isin(['all', 'floor1', 'floor5'])].copy()
    extra['floor'] = extra.subset.map({'all': 0, 'floor1': 1, 'floor5': 5})
    for key in ['model', 'control']:
        extra[key] = extra[key].replace({'none': 'raw', 'global': 'all_global', 'matched': 'global'})
    archive = pd.concat([original, extra.set_index(KEY)])
    size = 0
    for axis in ['rank', 'path']:
        subset = effects[effects.axis == axis].set_index(KEY)
        keys = subset.index.intersection(archive.index)
        if not archive.index.is_unique or not original.index.isin(keys).all() or len(keys) <= len(original):
            raise ValueError('Missing or repeated previous quartile comparisons.')
        a, b = archive.loc[keys], subset.loc[keys]
        np.testing.assert_array_equal(a[['valid', 'wins']], b[['valid', 'wins']])
        np.testing.assert_allclose(a[CHECK], b[CHECK], atol=1.e-9, rtol=1.e-8, equal_nan=True)
        size += len(keys)
    print(size, 'matched quartile effects checked against the original summaries.')


def direct(a, b, sample, record):
    keep = np.isfinite(a) & np.isfinite(b)
    delta = np.where(keep, a-b, 0.)
    np.testing.assert_array_equal([record.eligible, record.valid, record.undefined, record.wins],
                                  [len(a), keep.sum(), (~keep).sum(), (delta > 0.).sum()])
    if keep.sum():
        summary = [a[keep].mean(), b[keep].mean(), delta[keep].mean()]
    else:
        summary = [np.nan] * 3
    if keep.sum() > 1:
        sizes = keep[sample].sum(axis=1)
        values = delta[sample].sum(axis=1)
        summary.extend(np.quantile(values[sizes > 0] / sizes[sizes > 0], [.025, .975]))
    else:
        summary.extend([np.nan, np.nan])
    np.testing.assert_allclose(record[CHECK].to_numpy(float), summary, rtol=1.e-10, atol=1.e-12, equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=HERE)
    root = parser.parse_args().directory
    profile = pd.read_table(root / 'trend_genes.tsv', converters={k: numeric for k in METRICS})
    table = pd.read_table(root / 'trend_effects.tsv', converters={k: numeric for k in CHECK})
    if table.duplicated([*KEY, 'axis']).any() or set(table.panel) != set(COHORTS) or set(profile.panel) != set(COHORTS):
        raise ValueError('Unexpected summary records.')
    previous(table)
    n = 0
    for panel in COHORTS:
        expected, bands = reference(panel)
        genes = sorted(expected.dataset.unique())
        rows = profile[profile.panel == panel]
        idx = ['baseline', 'axis', 'model', 'dataset']
        design = pd.MultiIndex.from_product([BASES, ['rank', 'path'], MODELS, genes])
        if len(design) != len(rows) or set(design) != set(rows.set_index(idx).index):
            raise ValueError('Missing or duplicate gene rows.')
        for base in BASES:
            raw = bands[bands.baseline == base].groupby('dataset')
            minima = raw[['observed_n', 'observed_s', 'expected_n', 'expected_s']].min().min(axis=1)
            for axis in ['rank', 'path']:
                records = rows[(rows.baseline == base) & (rows.axis == axis)]
                panel_effects = table[(table.panel == panel) & (table.baseline == base) & (table.axis == axis)]
                effects = panel_effects.set_index(['floor', 'model', 'control', 'metric'])
                if len(effects) != 3 * len(TESTS) * len(METRICS):
                    raise ValueError('Incomplete effects.')
                for floor in [0, 1, 5]:
                    eligible = sorted(minima.index[minima >= floor])
                    size = len(eligible)
                    sample = np.random.default_rng(91183).integers(size, size=(10000, size)) if size else None
                    series = {k: v.set_index('dataset').loc[eligible] for k, v in records.groupby('model')}
                    for model, control in DIRECT:
                        for metric in METRICS:
                            a, b = [series[k][metric].to_numpy() for k in (control, model)]
                            direct(a, b, sample, effects.loc[(floor, model, control, metric)])
                            n += 1
    print(n, 'direct resamples verified from', len(profile), 'gene records.')


if __name__ == '__main__':
    main()
