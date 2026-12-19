"""Compare true and sampled training data on identical parent states and terminal sets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import DIRECTIONS, METHODS
from sampling import SOURCES, VARIANTS
from known_rates import ASSIGNMENTS, RATES, SEEDS
from distance_profile import bounds, frequencies

INDEX = ['dataset', 'seed', 'assignment', 'rates', 'model']
LOSSES = ['abs_log_ratio', 'profile_rms', 'pair_loss', 'allocation_loss', 'joint_loss']


def validate(frame, original, pilot):
    if set(frame.dataset) != set(SEEDS):
        raise ValueError('Unexpected simulation scaffold.')
    ref = original[original.model.isin(VARIANTS)].set_index(INDEX).sort_index()
    copy = frame[frame.source == 'conditional'].set_index(INDEX).sort_index()
    # A pilot with all slopes at zero can parse them as integers.
    pd.testing.assert_frame_equal(ref.astype(float), copy[ref.columns].astype(float),
                                  check_exact=False, rtol=1.e-11, atol=1.e-13)
    for name, first in SEEDS.items():
        seeds = range(first-1000, first-998) if pilot else range(first, first+64)
        wanted = pd.MultiIndex.from_product([seeds, ASSIGNMENTS, RATES, VARIANTS, SOURCES])
        sample = frame[frame.dataset == name].set_index([*INDEX[1:], 'source'])
        if not sample.index.is_unique or set(sample.index) != set(wanted):
            raise ValueError('Unexpected sampling design.')
    if not np.isfinite(frame[LOSSES]).all().all() or (frame[LOSSES] < -1.e-12).any().any():
        raise ValueError('Negative or undefined loss.')
    if (frame.groupby(['dataset', 'seed']).matches.nunique() != 1).any():
        raise ValueError('Terminal samples differ between arms.')
    fitted = frame[frame.model.isin(METHODS)]
    if not ((fitted[['t', 'u']] >= 0.) & (fitted[['t', 'u']] <= 1.)).all().all():
        raise ValueError('Invalid strength.')
    for term in DIRECTIONS:
        cols = ['allocation_loss', 'allocation_gain', 't', 'u', 'slope', 'pooled']
        a, b = [fitted[fitted.model == prefix + term].set_index(INDEX[:-1] + ['source']).sort_index()[cols]
                for prefix in ['joint_', 'split_']]
        np.testing.assert_allclose(a, b, atol=1.e-12, rtol=1.e-10)
    for term in ['none', *DIRECTIONS]:
        fixed = frame[(frame.model == term) & (frame.source == 'fixed_global')].set_index(INDEX).sort_index()
        np.testing.assert_allclose(fixed[LOSSES], copy[copy.index.get_level_values('model') == term][LOSSES],
                                   atol=1.e-12, rtol=1.e-10)


def comparisons():
    for source in ['fixed_global', 'sampled']:
        for control in ['none', 'VAP', 'joint_VAP', 'split_VA', 'split_VAS']:
            yield (source, 'split_VAP'), (source, control)
        for method in ['none', 'joint_VAP', 'split_VAP']:
            yield (source, method), ('conditional', method)
    for method in ['none', 'joint_VAP', 'split_VAP']:
        yield ('sampled', method), ('fixed_global', method)


def effects(frame):
    rng = np.random.default_rng(71413)
    for name in SEEDS:
        group = frame[frame.dataset == name]
        seeds = sorted(group.seed.unique())
        weights = frequencies(len(seeds), rng, 5000) / len(seeds)
        for (assignment, rates), rows in group.groupby(['assignment', 'rates']):
            arrays = {k: v.set_index('seed').loc[seeds, LOSSES].to_numpy()
                      for k, v in rows.groupby(['source', 'model'])}
            for a, b in comparisons():
                diff = arrays[b] - arrays[a]
                means = weights @ diff
                for j, metric in enumerate(LOSSES):
                    if (metric == 'allocation_loss' and a[0] == b[0] and b[1] == 'joint_VAP'):
                        continue
                    lower, upper = bounds(means[:, j])
                    yield dict(dataset=name, assignment=assignment, rates=rates, source=a[0], model=a[1],
                               reference=b[0], control=b[1], metric=metric, gain=means[0, j], low=lower,
                               high=upper, wins=(diff[:, j] > 0).sum())


def run(args):
    frame = pd.read_table(args.input)
    frame['allocation_loss'] = frame.joint_loss - frame.pair_loss
    validate(frame, pd.read_table(args.conditional), args.pilot)
    group = ['dataset', 'assignment', 'rates', 'source', 'model']
    means = frame.groupby(group, as_index=False)[['slope', 't', 'u', 'pooled', *LOSSES]].mean()
    sizes = frame.groupby(['dataset', 'seed'], as_index=False)[['matches', 'mass']].mean()
    fitted = frame[frame.model.str.startswith('split_')]
    columns = {}
    for k in ['t', 'u']:
        columns[k + '_zero'] = fitted[k] == 0.
        columns[k + '_one'] = fitted[k] == 1.
    limits = fitted.assign(**columns).groupby(group, as_index=False)[list(columns)].sum()
    args.out.mkdir()
    for key, data in dict(means=means, limits=limits, sizes=sizes, effects=pd.DataFrame(effects(frame))).items():
        data.to_csv(args.out / (key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(key, len(data), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['input', 'conditional', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--pilot', action='store_true')
    run(parser.parse_args())
