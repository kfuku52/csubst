"""Score known-rate controls with paired replicate resampling, preserving all arms of a seed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from known_rates import ASSIGNMENTS, METHODS, RATES, SEEDS
from distance_profile import bounds, frequencies

METRICS = ['count_gain', 'allocation_gain', 'joint_gain', 'abs_log_ratio', 'profile_rms']
DIRECTION = np.array([1., 1., 1., -1., -1.])
PAIRS = [(m, 'none') for m in METHODS] + [
    ('VAP', 'VA'), ('VAP', 'VAS'), ('VAPZ', 'VAP'), ('wide_VAP', 'wide_VA'), ('spline_VAP', 'spline_VA')]


def validate(frame, pilot=False):
    if set(frame.dataset) != set(SEEDS):
        raise ValueError('Missing or invalid scaffolds.')
    headers = ['seed', 'assignment', 'rates', 'model']
    for name, start in SEEDS.items():
        first = start - 1000 if pilot else start
        seeds = range(first, first + (2 if pilot else 64))
        idx = pd.MultiIndex.from_product([seeds, ASSIGNMENTS, RATES, ['none', *METHODS]])
        sub = frame[frame.dataset == name].set_index(headers)
        if not sub.index.is_unique or set(sub.index) != set(idx):
            raise ValueError(f'Incorrect paired design for {name}')
        if not np.isfinite(sub[METRICS + ['pooled', 'slope', 'contrast']]).all().all():
            raise ValueError('Undefined result.')
        np.testing.assert_allclose(sub.joint_gain, sub.count_gain + sub.allocation_gain, atol=1.e-12)
        np.testing.assert_allclose(sub.abs_log_ratio, sub.contrast.abs(), atol=1.e-14)
        known = sub.xs('known', level='rates')
        np.testing.assert_allclose(known.pooled, 0., atol=1.e-12)
        np.testing.assert_allclose(known.xs('none', level='model')[METRICS], 0., atol=1.e-12)
        if (known[METRICS[:3]] > 1.e-12).any().any():
            raise AssertionError('Improvement against a known reference.')
        for _, group in sub.groupby(level=headers[:3]):
            np.testing.assert_allclose(group.pooled, group.pooled.iloc[0], atol=1.e-12)
            np.testing.assert_array_equal(group.slope, group.slope.iloc[0])


def rows(frame, pilot=False):
    validate(frame, pilot)
    rng = np.random.default_rng(71413)
    for name in SEEDS:
        sample = frame[frame.dataset == name]
        ids = sorted(sample.seed.unique())
        weights = frequencies(len(ids), rng, 5000) / len(ids)
        for rates in RATES:
            values = {k: v.set_index('seed').loc[ids, METRICS].to_numpy()
                      for k, v in sample[sample.rates == rates].groupby(['assignment', 'model'])}
            for model, control in PAIRS:
                changes = {a: (values[a, model] - values[a, control]) * DIRECTION for a in ASSIGNMENTS}
                changes['difference'] = changes['original'] - changes['permuted']
                for label, gain in changes.items():
                    estimates = weights @ gain
                    for k, metric in enumerate(METRICS):
                        low, high = bounds(estimates[:, k])
                        yield dict(dataset=name, rates=rates, model=model, control=control, assignment=label,
                                   metric=metric, draws=len(ids), mean=estimates[0, k], low=low, high=high,
                                   wins=(gain[:, k] > 0.).sum())


def evaluate(source, out, pilot):
    frame = pd.read_table(source)
    effects = pd.DataFrame(rows(frame, pilot))
    means = frame.groupby(['dataset', 'rates', 'assignment', 'model'], as_index=False)[
        METRICS + ['pooled', 'slope', 'contrast']].mean()
    out.mkdir()
    for table, filename in [(effects, 'effects.tsv'), (means, 'means.tsv')]:
        table.to_csv(out / filename, sep='\t', index=False, float_format='%.10g')
        print(filename, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    evaluate(args.source, args.out, args.pilot)
