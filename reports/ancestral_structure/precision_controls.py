"""Recover undefined odds scores for the early fixed-point enzyme controls."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from fit_varying import HERE, KEY, counts
from all_sites import features
from overview import BANDS, COMMON, CONTROL
from scores import score
from slopes import trial

LABEL = 'empirical_all'


def recover(root, original):
    cb, obs, primary, parent = counts(root)
    maps = features(parent, cb[KEY].to_numpy(), pd.read_table(root / 'contacts.tsv'))
    cb[LABEL] = primary[LABEL].sum(axis=1)
    predictions = trial(cb, np.ones(len(cb), bool), primary[LABEL], obs, maps, LABEL, [])
    actual = pd.concat([cb, predictions], axis=1, verify_integrity=True)
    printed = pd.read_table(root / 'counts.tsv').set_index(KEY)
    if not printed.index.is_unique or not original.index.is_unique:
        raise ValueError('Duplicate pair or control.')
    printed = printed.loc[pd.MultiIndex.from_frame(cb[KEY])].reset_index()
    bad = (printed.ECSany2spe == 0.) & (printed.OCSany2spe > 0.)
    if bad.sum() != 1 or not (actual.loc[bad, 'ECSany2spe'] > 0.).all():
        raise ValueError('Expected one recovered S expectation in each affected enzyme.')
    pair = actual.loc[bad].iloc[0]
    fixed = actual.assign(ECSany2spe=printed.ECSany2spe, OCSany2spe=printed.OCSany2spe)
    band = np.searchsorted(actual.dist_bl.quantile([.25, .5, .75]).to_numpy(), actual.dist_bl)
    cols = [*COMMON, 'expected_n', *BANDS, 'abs_log_ratio', 'count_gain', 'allocation_gain']
    rows = []
    for name, key in {**CONTROL, 'global': 'global', 'free_contact': 'combined'}.items():
        result = score(actual, band, LABEL, name)
        prior = score(fixed, band, LABEL, name)
        if prior['impossible_s'] != 1 or np.isfinite(prior['odds_gain']) or not np.isfinite(result['odds_gain']):
            raise ValueError('Unexpected support in the printed or unrounded S counts.')
        np.testing.assert_allclose([result[k] for k in cols], original.loc[key, cols].to_numpy(float),
                                   rtol=1.e-9, atol=1.e-12)
        if name in CONTROL:
            if not pd.isna(original.at[key, 'odds_gain']):
                raise ValueError('Refusing to replace a defined score.')
            rows.append(dict(panel='enzymes', dataset=root.name, baseline=LABEL, model=key,
                             **{k: int(pair[k]) for k in KEY}, observed_s=pair.OCSany2spe,
                             expected_s=pair.ECSany2spe, odds_gain=result['odds_gain']))
        else:
            np.testing.assert_allclose(result['odds_gain'], original.at[key, 'odds_gain'], rtol=1.e-9, atol=1.e-12)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    previous = pd.read_table(HERE / 'profiles.tsv')
    enzymes = previous[(previous.panel == 'enzymes') & (previous.baseline == LABEL)]
    missing = enzymes[enzymes.odds_gain.isna()]
    results = []
    for gene in sorted(missing.dataset.unique()):
        root = args.fits.resolve() / gene
        with TemporaryDirectory() as tmp, chdir(tmp), open('fit.log', 'w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            results.extend(recover(root, enzymes[enzymes.dataset == gene].set_index('model')))
    if not results or len(results) != len(missing):
        raise ValueError('Unexpected missing controls.')
    pd.DataFrame(results).to_csv(args.out, sep='\t', index=False, mode='x', float_format='%.17g')
    print(len(results), 'unrounded odds scores recovered.')


if __name__ == '__main__':
    main()
