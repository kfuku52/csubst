"""Check the positive control and quantify paired differences across ancestral realizations."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def summarize(raw):
    rng = np.random.default_rng(41767)
    rows = []
    for dataset, frame in raw.groupby('dataset'):
        seeds = np.unique(frame.seed)
        samples = rng.integers(len(seeds), size=(5000, len(seeds)))
        for scenario, batch in frame.groupby('scenario'):
            methods = {k: a.set_index('seed').loc[seeds] for k, a in batch.groupby('method')}
            ceiling = methods['ceiling']
            np.testing.assert_allclose(ceiling.estimate, ceiling.target, atol=1.e-13)
            np.testing.assert_allclose(ceiling.estimate_contrast, ceiling.target_contrast, atol=1.e-13)
            for variant in methods.values():
                assert (variant.count_gain <= ceiling.count_gain + 1.e-11).all()
                assert (variant.allocation_gain <= ceiling.allocation_gain + 1.e-11).all()
                np.testing.assert_allclose(variant.estimate - variant.target, variant.log_error, atol=5.e-12)
                np.testing.assert_allclose(variant.estimate_contrast - variant.target_contrast,
                                           variant.contrast_error, atol=5.e-12)
            for control in ('none', 'constant', 'global', 'sequence', 'shuffle', 'ceiling'):
                for key in ['count_gain', 'allocation_gain', 'site_gain', 'abs_log_error', 'abs_contrast_error']:
                    change = (methods['contact'][key] - methods[control][key]).to_numpy()
                    lo, hi = np.quantile(change[samples].mean(axis=1), [.025, .975])
                    rows.append(dict(dataset=dataset, scenario=scenario, control=control, metric=key,
                                     mean=change.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    results = summarize(pd.read_table(args.work / 'replicates.tsv'))
    results.to_csv(args.work / 'oracle_deltas.tsv', sep='\t', index=False, float_format='%.10g')
    print(results[(results.control == 'global') & results.scenario.isin(['contact', 'random']) &
                  results.metric.isin(['allocation_gain', 'count_gain'])].to_string(index=False))
