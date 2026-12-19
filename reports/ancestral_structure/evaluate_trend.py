"""Compare continuous residual trends and quartile changes on identical held-out estimates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from distance_inputs import BASES, COHORTS, MODELS, load, reference, signature
from distance_trend import axes, offset_fit
from evaluate_margins import bounds, frequencies, weighted_mean
from summary_tables import TESTS

METRICS = ['absolute', 'gain', 'abs_log_ratio', 'profile_rms']


def measure(data, panel, name, expected):
    order = axes(data['dist_bl'])
    y, z = data['OCNany2spe'], data['OCSany2spe']
    for label in BASES:
        es = data['codon_ECS' if label == 'codon' else 'ECSany2spe']
        estimates = expected[expected.baseline == label].set_index('model')
        for model in MODELS:
            en = data[label + '/' + model]
            old = estimates.loc[model]
            for axis, x in order.items():
                fit = offset_fit(x, y, z, en, es)
                yield dict(panel=panel, baseline=label, dataset=name, model=model, axis=axis, **fit,
                           abs_log_ratio=old.abs_log_ratio, profile_rms=old.profile_rms)


def effects(data, bands, genes):
    totals = ['observed_n', 'observed_s', 'expected_n', 'expected_s']
    smallest = bands.groupby('dataset')[totals].min().min(axis=1).loc[genes].to_numpy()
    groups = {k: group.set_index('dataset').loc[genes] for k, group in data.groupby('model')}
    for threshold in [0, 1, 5]:
        ok = smallest >= threshold
        size = ok.sum()
        weights = frequencies(size, np.random.default_rng(91183), 10000) if size else None
        for model, control in TESTS:
            old, new = [groups[k][ok] for k in (control, model)]
            x, y = old.slope.to_numpy(), new.slope.to_numpy()
            a, b = old[METRICS].to_numpy(), new[METRICS].to_numpy()
            delta = a - b
            draws = weighted_mean(weights, delta) if size else np.full((1, len(METRICS)), np.nan)
            for i, metric in enumerate(METRICS):
                info = {}
                good = np.isfinite(delta[:, i])
                low, high = bounds(draws[:, i]) if good.sum() > 1 else (np.nan, np.nan)
                if metric == 'absolute':
                    info = dict(signed_before=x[good].mean() if good.any() else np.nan,
                                signed_after=y[good].mean() if good.any() else np.nan,
                                flips=(x[good] * y[good] < 0.).sum())
                yield dict(floor=threshold, model=model, control=control, metric=metric, eligible=size,
                           valid=good.sum(), undefined=(~good).sum(), wins=(delta[good, i] > 0.).sum(),
                           gain=draws[0, i], low=low, high=high, before=a[good, i].mean() if good.any() else np.nan,
                           after=b[good, i].mean() if good.any() else np.nan, **info)


def evaluate(root, panel, source):
    expected, bands = reference(panel)
    folder = root / ('distance-' + panel)
    genes = sorted(expected.dataset.unique())
    rows, contrasts = [], []
    for gene in genes:
        data = load(folder / (gene + '.npz'), panel, gene, source, expected)
        rows.extend(measure(data, panel, gene, expected[expected.dataset == gene]))
        print(panel, gene, 'complete', flush=True)
    table = pd.DataFrame(rows)
    for (label, axis), group in table.groupby(['baseline', 'axis']):
        checks = ['pairs', 'active', 'zero_support', 'empty', 'impossible', 'status']
        if (group.groupby('dataset')[checks].nunique() != 1).any().any():
            raise ValueError('Models have different informative sets.')
        for row in effects(group, bands[bands.baseline == label], genes):
            contrasts.append(dict(panel=panel, baseline=label, axis=axis, **row))
    return table, pd.DataFrame(contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--panels', choices=COHORTS, nargs='+', default=COHORTS)
    args = parser.parse_args()
    source = signature()
    profiles, contrasts = zip(*(evaluate(args.root, panel, source) for panel in args.panels), strict=True)
    args.out.mkdir()
    for key, frames in [('genes', profiles), ('effects', contrasts)]:
        data = pd.concat(frames, ignore_index=True)
        data.to_csv(args.out / ('trend_' + key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.17g')
        print(key, len(data), 'records')


if __name__ == '__main__':
    main()
