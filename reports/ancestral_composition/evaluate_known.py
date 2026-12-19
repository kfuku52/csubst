"""Score known-rate controls with paired replicate resampling, preserving all arms of a seed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from known_rates import ASSIGNMENTS, METHODS, RATES, SEEDS
import adaptive
from distance_profile import bounds, frequencies

METRICS = ['count_gain', 'allocation_gain', 'joint_gain', 'abs_log_ratio', 'profile_rms']
DIRECTION = np.array([1., 1., 1., -1., -1.])
PAIRS = [(m, 'none') for m in METHODS] + [
    ('VAP', 'VA'), ('VAP', 'VAS'), ('VAPZ', 'VAP'), ('wide_VAP', 'wide_VA'), ('spline_VAP', 'spline_VA')]


def validate(frame, pilot=False, methods=METHODS):
    if set(frame.dataset) != set(SEEDS):
        raise ValueError('Missing or invalid scaffolds.')
    headers = ['seed', 'assignment', 'rates', 'model']
    for name, start in SEEDS.items():
        first = start - 1000 if pilot else start
        seeds = range(first, first + (2 if pilot else 64))
        idx = pd.MultiIndex.from_product([seeds, ASSIGNMENTS, RATES, ['none', *methods]])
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


def rows(frame, pilot=False, methods=METHODS, comparisons=PAIRS):
    validate(frame, pilot, methods)
    rng = np.random.default_rng(71413)
    for name in SEEDS:
        sample = frame[frame.dataset == name]
        ids = sorted(sample.seed.unique())
        weights = frequencies(len(ids), rng, 5000) / len(ids)
        for rates in RATES:
            values = {k: v.set_index('seed').loc[ids, METRICS].to_numpy()
                      for k, v in sample[sample.rates == rates].groupby(['assignment', 'model'])}
            for model, control in comparisons:
                changes = {a: (values[a, model] - values[a, control]) * DIRECTION for a in ASSIGNMENTS}
                changes['difference'] = changes['original'] - changes['permuted']
                for label, gain in changes.items():
                    estimates = weights @ gain
                    for k, metric in enumerate(METRICS):
                        low, high = bounds(estimates[:, k])
                        yield dict(dataset=name, rates=rates, model=model, control=control, assignment=label,
                                   metric=metric, draws=len(ids), mean=estimates[0, k], low=low, high=high,
                                   wins=(gain[:, k] > 0.).sum())


def verify_reference(frame, source):
    reference = pd.read_table(source)
    keys = ['dataset', 'seed', 'assignment', 'rates', 'model']
    fixed = frame[~frame.model.isin(adaptive.METHODS)]
    pd.testing.assert_frame_equal(reference.set_index(keys).sort_index(),
                                  fixed[reference.columns].set_index(keys).sort_index(), check_exact=True)
    extra = frame[frame.model.isin(adaptive.METHODS)]
    if not (extra[['t', 'u']].ge(0.) & extra[['t', 'u']].le(1.)).all().all():
        raise ValueError('Invalid strengths.')
    for name in adaptive.DIRECTIONS:
        a, b = [extra[extra.model == prefix + name].set_index(keys[:-1]).sort_index()
                for prefix in adaptive.MODES]
        np.testing.assert_allclose(a[['t', 'u', 'allocation_gain']], b[['t', 'u', 'allocation_gain']],
                                   atol=1.e-12, rtol=1.e-12)


def evaluate(source, out, pilot, reference=None):
    frame = pd.read_table(source)
    cols = METRICS + ['pooled', 'slope', 'contrast']
    if reference:
        verify_reference(frame, reference)
        effects = pd.DataFrame(rows(frame, pilot, [*METHODS, *adaptive.METHODS], adaptive.COMPARISONS))
        frame = frame[frame.model.isin(adaptive.METHODS)]
        cols.extend(['t', 'u'])
    else:
        effects = pd.DataFrame(rows(frame, pilot))
    means = frame.groupby(['dataset', 'rates', 'assignment', 'model'], as_index=False)[cols].mean()
    out.mkdir()
    for table, filename in [(effects, 'effects.tsv'), (means, 'means.tsv')]:
        table.to_csv(out / filename, sep='\t', index=False, float_format='%.10g')
        print(filename, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--adaptive-reference', type=Path, help='Verify fixed predictions before adaptive comparisons.')
    args = parser.parse_args()
    evaluate(args.source, args.out, args.pilot, args.adaptive_reference)
