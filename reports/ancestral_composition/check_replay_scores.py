"""Check paired reconstruction score intervals against explicit seed resampling."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from evaluate_shrink_refits import (ALL, DECAY, ERRORS, FITS, FIXED, PARAMS, SCORES, TESTS, VARIABLE,
                                    frequencies, paired, summaries)


def test():
    rng = np.random.default_rng(98732)
    rows = []
    for k in range(12):
        for fit in FITS:
            mass = rng.uniform(.1, 5.) if k else 0.
            for method in ['new', 'ref']:
                info = {name: rng.uniform() for name in [*ERRORS, *SCORES]}
                if k == (4 if fit == 'four' else 6) and method == 'new':
                    info['profile_error'] = info['count_gain'] = np.nan
                rows.append(dict(seed=k, fit=fit, distance='inferred', model=method, mass=mass, **info))
    table = pd.DataFrame(rows)
    weights = frequencies(12, np.random.default_rng(39551), 5000)
    sample = np.random.default_rng(39551).integers(12, size=(5000, 12))
    sample = np.vstack([np.arange(12), sample])
    stats = pd.DataFrame(paired(table, weights, [('new', 'ref')])).set_index(['fit', 'metric'])
    for metric in ERRORS + SCORES:
        diff, mass, valid = {}, {}, {}
        for f in FITS:
            rows = table[table.fit == f]
            a, b = [rows[rows.model == k] for k in ['new', 'ref']]
            diff[f] = (a[metric].to_numpy() - b[metric].to_numpy()) * (-1 if metric in ERRORS else 1)
            mass[f] = a.mass.to_numpy() if metric in SCORES else np.ones(12)
            valid[f] = np.isfinite(diff[f]) & (mass[f] > 0.)
        for key in [*FITS, 'four_minus_single']:
            mask = valid[key] if key in FITS else valid['four'] & valid['single']
            values = np.zeros(len(sample))
            for fit, sign in ([(key, 1.)] if key in FITS else [('four', 1.), ('single', -1.)]):
                num = np.where(mask[sample], diff[fit][sample], 0.).sum(axis=1)
                den = np.where(mask[sample], mass[fit][sample], 0.).sum(axis=1)
                values += sign * num / den
            row = stats.loc[key, metric]
            assert row.valid == mask.sum() and row.undefined == (~mask).sum()
            np.testing.assert_allclose(row[['gain', 'low', 'high']].to_numpy(float),
                                       [values[0], *np.quantile(values[1:], [.025, .975])], atol=1.e-14)
    print('Reproduced 15 paired estimates and intervals with zero mass and unequal missing seeds.')


def pipeline(out):
    """Run both summary paths with all model names and known signal shifts."""
    rows = []
    for fit in FITS:
        for k in range(3):
            for arm in ['signal', 'drift']:
                for i, model in enumerate(ALL):
                    shift = float(arm == 'signal')
                    info = {name: float(i) for name in [*ERRORS, *SCORES, *PARAMS]}
                    rows.append(dict(dataset='test', arm=arm, seed=k, fit=fit, distance='inferred', model=model,
                                     baseline='codon', mass=1., contrast=k + .25*shift, target_contrast=.5*shift,
                                     level=k + shift, target_level=shift, **info))
    assert len(ALL) == len(set(ALL))
    summaries(pd.DataFrame(rows), out)
    for folder, models, tests in [(out, FIXED, TESTS), (out / 'varying', ['raw', 'global', *VARIABLE], DECAY)]:
        assert len(tests) == len(set(tests))
        effects, shifts, means = [pd.read_table(folder / (key + '.tsv')) for key in ['effects', 'shifts', 'means']]
        assert set(means.model) == set(shifts.model) == set(models)
        assert set(zip(effects.model, effects.control)) == set(tests)
        assert len(effects) == len(tests) * 2 * 3 * (len(ERRORS) + len(SCORES))
        assert set(shifts[shifts.metric == 'contrast'].bias) == {-.25}
        assert set(shifts[shifts.metric == 'level'].bias) == {0.}
        contrast = effects[(effects.model == 'global') & (effects.control == 'raw') & (effects.fit == 'four')]
        assert set(contrast[contrast.metric.isin(ERRORS)].gain) == {-1.}
        assert set(contrast[contrast.metric.isin(SCORES)].gain) == {1.}
    print('Verified all fixed and varying-slope comparisons and both signal shift summaries.')


if __name__ == '__main__':
    test()
    with TemporaryDirectory() as tmp:
        pipeline(Path(tmp) / 'results')
