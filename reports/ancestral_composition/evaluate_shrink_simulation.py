"""Check and summarize population losses from matched simulated calibration sets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shrink_simulation import FIRST, RATES, SOURCES, PROPOSALS
from distance_profile import bounds, frequencies

PARAMS = ['matches', 'raw_slope', 'slope', 'r_global', 't', 'r_site', 'h']
LOSSES = ['abs_log_ratio', 'profile_rms', 'pair_loss', 'allocation_loss', 'joint_loss', 'abs_pooled']
GROUP = ['dataset', 'seed', 'rates', 'source']


def check(frame, pilot):
    if set(frame.dataset) != set(FIRST):
        raise ValueError('Unexpected scaffold.')
    for name, first in FIRST.items():
        seeds = range(first-1000, first-998) if pilot else range(first, first+64)
        expected = pd.MultiIndex.from_product([seeds, RATES, SOURCES, PROPOSALS])
        observed = frame[frame.dataset == name].set_index([*GROUP[1:], 'model']).index
        if not observed.is_unique or set(observed) != set(expected):
            raise ValueError('Incomplete or duplicated simulation output.')
    if (not np.isfinite(frame[PARAMS+LOSSES]).all().all() or (frame[PARAMS+LOSSES] < -1.e-12).any().any()
            or (frame[['r_global', 't', 'r_site', 'h']] > 1.).any().any()):
        raise ValueError('Invalid population loss or adjustment strength.')
    if ((frame.groupby(GROUP)[PARAMS].nunique() != 1).any().any()
            or (frame.groupby(GROUP[:2]).matches.nunique() != 1).any()):
        raise ValueError('Background data or common calibration differs between models.')
    np.testing.assert_allclose(frame.h, frame.t * frame.r_site, atol=1.e-13)
    np.testing.assert_allclose(frame.slope, frame.raw_slope * frame.r_global, atol=1.e-13)
    np.testing.assert_allclose(frame.abs_log_ratio, frame.contrast.abs(), atol=1.e-13)
    by_model = {name: data.set_index(GROUP).sort_index() for name, data in frame.groupby('model')}
    for key, sample in by_model.items():
        for metric in ['pair', 'allocation', 'joint']:
            gain = ('count' if metric == 'pair' else metric) + '_gain'
            loss = metric + '_loss'
            np.testing.assert_allclose(by_model['raw'][loss] - sample[loss], sample[gain], atol=1.e-12)
        if key == 'raw':
            continue
        baseline = by_model['damped_global' if key.startswith('damped_') else 'global']
        np.testing.assert_allclose(sample.pooled, baseline.pooled, atol=1.e-13)
        if 'pair_' in key:
            np.testing.assert_allclose(sample.allocation_loss, baseline.allocation_loss, atol=1.e-13)
        if key.startswith('damped_'):
            neutral = sample.h == 0.
            np.testing.assert_allclose(sample.loc[neutral, LOSSES], baseline.loc[neutral, LOSSES], atol=1.e-12)
    exact = frame[(frame.rates == 'known') & (frame.source == 'conditional')]
    check = exact[(exact.model == 'raw') | exact.model.str.startswith('damped_')]
    np.testing.assert_allclose(check[LOSSES + ['h', 'slope', 'r_global']], 0., atol=1.e-12)


def comparisons():
    for source in SOURCES:
        for method in ['global', 'site_VAP', 'pair_VAP', 'site_VA', 'pair_VA']:
            yield (source, 'damped_' + method), (source, method)
        for prefix in ['', 'damped_']:
            yield (source, prefix + 'global'), (source, 'raw')
            for kind in ['pair_', 'site_']:
                for control in ['global', kind + 'VA', kind + 'VAS']:
                    yield (source, prefix + kind + 'VAP'), (source, prefix + control)
    for method in ['global', 'site_VAP', 'pair_VAP', 'damped_global', 'damped_site_VAP', 'damped_pair_VAP']:
        yield ('sampled', method), ('conditional', method)


def effects(frame):
    rng = np.random.default_rng(91293)
    for name in FIRST:
        group = frame[frame.dataset == name]
        seeds = sorted(group.seed.unique())
        weights = frequencies(len(seeds), rng, 5000) / len(seeds)
        for rates, rows in group.groupby('rates'):
            arrays = {k: v.set_index('seed').loc[seeds, LOSSES].to_numpy()
                      for k, v in rows.groupby(['source', 'model'])}
            for a, b in comparisons():
                diff = arrays[b] - arrays[a]
                means = weights @ diff
                for j, metric in enumerate(LOSSES):
                    low, high = bounds(means[:, j])
                    yield dict(dataset=name, rates=rates, source=a[0], model=a[1], reference=b[0], control=b[1],
                               metric=metric, gain=means[0, j], low=low, high=high, wins=(diff[:, j] > 1.e-12).sum(),
                               ties=(np.abs(diff[:, j]) <= 1.e-12).sum())


def run(args):
    frame = pd.read_table(args.input)
    frame['allocation_loss'] = frame.joint_loss - frame.pair_loss
    frame['abs_pooled'] = frame.pooled.abs()
    check(frame, args.pilot)
    keys = ['dataset', 'rates', 'source']
    avg = frame.groupby([*keys, 'model'], as_index=False)[['contrast', 'pooled', *LOSSES]].mean()
    fits = frame[frame.model == 'raw'].copy()
    fits['global_zero'] = fits.slope == 0.
    fits['h_zero'] = fits.h == 0.
    summary = fits.groupby(keys, as_index=False)[[*PARAMS, 'global_zero', 'h_zero']].mean()
    args.out.mkdir()
    for name, table in dict(means=avg, strengths=summary, effects=pd.DataFrame(effects(frame))).items():
        table.to_csv(args.out / (name + '.tsv'), sep='\t', index=False, float_format='%.10g')
        print(name, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['input', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--pilot', action='store_true')
    run(parser.parse_args())
