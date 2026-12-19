"""Paired known-parent contrasts with matched rates, geometry and simulated states."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rate_oracle import FIRST, SCENARIOS
from panel_score import bounds, frequencies

METRICS = ['slope', 'allocation_gain', 'count_gain', 'reduction']
BASE_TERMS = ['raw', 'centered', 'background']
TERMS = [*BASE_TERMS, *(t + '_swap' for t in BASE_TERMS)]


def summarize(frame, n=64):
    rng = np.random.default_rng(65421)
    means, comparisons = [], []
    keys = ['scenario', 'rates', 'term']
    if set(frame.dataset) != set(FIRST) or len(frame) != 2 * n * 3 * 2 * 6:
        raise ValueError('Unexpected simulation size.')
    if not np.isfinite(frame[METRICS + ['gamma', 'train', 'original', 'corrected']].to_numpy()).all():
        raise ValueError('Non-finite simulation result.')
    np.testing.assert_allclose(frame.reduction, frame.original.abs() - frame.corrected.abs(), atol=1.e-14)
    if (frame.train < -1.e-14).any():
        raise ValueError('The signed grid includes the unmodified reference.')
    for dataset, start in FIRST.items():
        group = frame[frame.dataset == dataset]
        weights = frequencies(n, rng, 5000)
        table = {}
        for key, df in group.groupby(keys):
            part = df.sort_values('seed')
            np.testing.assert_array_equal(part.seed, np.arange(start, start + n))
            table[key] = part
            if key[1] == 'known' and key[0] in ['independent', 'random']:
                np.testing.assert_allclose(part[METRICS + ['gamma', 'original', 'corrected']], 0., atol=1.e-12)
            values = part[METRICS + ['gamma', 'original', 'corrected']].mean().to_dict()
            means.append(dict(dataset=dataset, **dict(zip(keys, key, strict=True)), **values,
                              negative=(part.gamma < 0.).sum(), zero=(part.gamma == 0.).sum(),
                              positive=(part.gamma > 0.).sum()))
        for scenario in SCENARIOS:
            for rate in ['known', 'omitted']:
                for suffix in ['', '_swap']:
                    raw, centered, background = [table[scenario, rate, term + suffix] for term in BASE_TERMS]
                    np.testing.assert_allclose(raw.slope, centered.slope.to_numpy() + background.slope.to_numpy(),
                                               rtol=0., atol=1.e-14)
                    np.testing.assert_allclose([raw.original, centered.original], [background.original] * 2,
                                               rtol=0., atol=1.e-14)

        def compare(kind, first, second):
            change = table[first][METRICS].to_numpy() - table[second][METRICS].to_numpy()
            boot = weights @ change / n
            for i, metric in enumerate(METRICS):
                low, high = bounds(boot[:, i])
                comparisons.append(dict(dataset=dataset, question=kind,
                                        first='/'.join(first), second='/'.join(second), metric=metric,
                                        mean=boot[0, i], low=low, high=high))

        for scenario in SCENARIOS:
            for term in TERMS:
                compare('omission', (scenario, 'omitted', term), (scenario, 'known', term))
            for rate in ['known', 'omitted']:
                for term in BASE_TERMS:
                    compare('orientation', (scenario, rate, term), (scenario, rate, term + '_swap'))
                compare('centering', (scenario, rate, 'centered'), (scenario, rate, 'raw'))
        for rate in ['known', 'omitted']:
            for term in TERMS:
                compare('driver', ('spatial', rate, term), ('random', rate, term))
    return pd.DataFrame(means), pd.DataFrame(comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replicates', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    estimates, effects = summarize(pd.read_table(args.replicates))
    args.out.mkdir()
    for key, data in [('means', estimates), ('contrasts', effects)]:
        data.to_csv(args.out / (key + '.tsv'), sep='\t', index=False, float_format='%.10g')
    print(len(estimates), 'means and', len(effects), 'paired comparisons.')
