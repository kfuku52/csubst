"""Evaluate conditional scores, pair accuracy and distance trends under frozen weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compose import BASES, MODELS, registry
from relaxed import EXPANDED
from conditional import PANELS
from distance_profile import QUARTILES, bounds, dispersion, frequencies, weighted_mean

COMPARISONS = [(key, 'none') for key in ['fixed', *MODELS]] + [
    ('VAP', 'VA'), ('VAP', 'VAS'), ('VP', 'V'), ('VP', 'VS'), ('VAP', 'VP'), ('VAP', 'fixed'),
    ('VAPZ', 'VAP'), ('VAPZ', 'VAPZs'), ('VAPZ', 'fixed'), ('VA', 'V')]
METRICS = ['joint_gain', 'allocation_gain', 'count_gain', 'odds_gain', 'abs_log_ratio', 'profile_rms']
RELAXED = [(kind + candidate, kind + control if wider else control)
           for kind in ['wide_', 'spline_']
           for candidate, control, wider in [('VAP', 'VA', True), ('VAP', 'VAS', True),
                                              ('VA', 'VAP', False), ('VAP', 'VAP', False),
                                              ('VAP', 'none', False), ('VA', 'none', False)]]


def validate(frame, panel, genes, relaxed=False, *, methods=None):
    models = ['none', 'fixed', *MODELS] if methods is None else list(methods)
    if relaxed:
        models.extend(EXPANDED)
    keys = ['dataset', 'baseline', 'model']
    expected = pd.MultiIndex.from_product([genes, BASES, models])
    if (set(frame.panel) != {panel} or frame.duplicated(keys).any()
            or set(frame.set_index(keys).index) != set(expected)):
        raise ValueError('Incomplete prediction set.')
    for _, block in frame.groupby(keys[:2]):
        for key in ['observed_n', 'observed_s', 'expected_n', 'expected_s', 'pairs']:
            np.testing.assert_allclose(block[key], block[key].iloc[0], atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(frame.joint_gain, frame.count_gain + frame.allocation_gain,
                               rtol=1.e-9, atol=1.e-12, equal_nan=True)
    q = frame[QUARTILES].to_numpy(float)
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    return frame.assign(profile_rms=dispersion(logs)[:, 0])


def contrast(frame, genes, comparisons=COMPARISONS):
    weights = frequencies(len(genes), np.random.default_rng(91183), 10000)
    for baseline, rows in frame.groupby('baseline'):
        prof = {name: item.set_index('dataset').loc[genes, METRICS].to_numpy()
                for name, item in rows.groupby('model')}
        for model, control in comparisons:
            a, b = prof[model], prof[control]
            changes = (a - b) * np.array([1., 1., 1., 1., -1., -1.])
            means = weighted_mean(weights, changes)
            for j, name in enumerate(METRICS):
                low, high = bounds(means[:, j])
                finite = np.isfinite(changes[:, j])
                paired = changes[finite, j]
                count = len(paired)
                yield dict(baseline=baseline, model=model, control=control, metric=name, valid=count,
                           undefined=len(genes) - count, gain=means[0, j], low=low, high=high,
                           median=np.median(paired) if count else np.nan,
                           wins=(paired > 0.).sum(), ties=(paired == 0.).sum(),
                           model_mean=a[finite, j].mean() if count else np.nan,
                           control_mean=b[finite, j].mean() if count else np.nan)


def run(args):
    genes, _ = registry(args.panel)
    frame = validate(pd.read_table(args.root / 'genes.tsv'), args.panel, genes, args.relaxed)
    comparisons = RELAXED if args.relaxed else COMPARISONS
    tables = dict(genes=frame, contrasts=pd.DataFrame(contrast(frame, genes, comparisons)))
    if args.quality:
        quality = pd.read_table(args.quality)
        if sorted(quality.gene) != genes:
            raise ValueError('Unexpected set of fit audits.')
        keep = sorted(quality.loc[quality[['nonfinite', 'warning_lines']].eq(0).all(axis=1), 'gene'])
        if keep and len(keep) < len(genes):
            tables['sensitivity'] = pd.DataFrame(contrast(frame[frame.dataset.isin(keep)], keep, comparisons))
    args.out.mkdir()
    for name, table in tables.items():
        table.to_csv(args.out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--quality', type=Path)
    parser.add_argument('--relaxed', action='store_true', help='Summarize the variability sensitivity analysis.')
    run(parser.parse_args())
