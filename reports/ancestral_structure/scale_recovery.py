"""Replay the full-precision equal-curvature and penalty controls on the paired fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exchange import evaluate_replays, trial_options
from evaluate_scale import HERE, TESTS, estimates, load_weights


def verify_shared(folder, reference):
    """The exact G-only fit at limit one and the raw baseline are common to both analyses."""
    mapping = {'raw': 'raw', 'scaled_1_G': 'unit_G'}
    for name, columns in [('means', ['arm']), ('shifts', ['metric'])]:
        keys = ['dataset', 'fit', 'baseline', 'distance', 'model', *columns]
        table = pd.read_table(folder / (name + '.tsv'))
        previous = pd.read_table(reference / (name + '.tsv'))
        new = table[table.model.isin(mapping)].copy()
        new['model'] = new.model.map(mapping)
        old = previous[previous.model.isin(mapping.values())]
        if not len(new) or not len(old):
            raise ValueError('Missing common predictions.')
        a, b = [frame.set_index(keys).sort_index() for frame in [old, new]]
        if not a.index.is_unique:
            raise ValueError('Repeated control predictions.')
        pd.testing.assert_index_equal(a.index, b.index)
        for k in a:
            if pd.api.types.is_numeric_dtype(a[k]):
                np.testing.assert_allclose(a[k], b[k], rtol=1.e-9, atol=1.e-11, equal_nan=True)
            else:
                pd.testing.assert_series_equal(a[k], b[k])
        print(len(new), name, 'from the original replays verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    trial_options(parser)
    parser.add_argument('--weights', type=Path, default=HERE / 'scale_weights.tsv')
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.reference):
        parser.error('Use --reference with --out to check the two shared predictions.')
    evaluate_replays(args, projector=estimates, weights=load_weights(args.weights), tests=TESTS)
    if args.out:
        verify_shared(args.out, args.reference)
