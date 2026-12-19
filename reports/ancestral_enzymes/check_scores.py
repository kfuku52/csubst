"""Validate pair scores, zeros and gene-level resampling on transparent counts."""
from pathlib import Path

import numpy as np
import pandas as pd

from scores import BASES, MODELS, log_change, paired, score, summarize_gene


def checks():
    frame = pd.DataFrame(dict(OCNany2spe=[0., 4., 1., 8.], OCSany2spe=[0., 3., 2., 1.],
                              ECSany2spe=[0., 1., 1., 1.], N=[0., 4., 2., 3.]))
    frame['N:global'] = [0., 8., 1., 6.]
    frame['N:global:allocation'] = [.0, .5, .1, .7]
    result = score(frame, np.arange(4), 'N', 'global')
    np.testing.assert_allclose(result['count_gain'], (11. * np.log(2.) - 6.) / 13.)
    np.testing.assert_allclose(result['allocation_gain'], .1)
    np.testing.assert_allclose(result['q4'], 8. / 6.)
    assert result['zero_n'] == result['zero_s'] == 1 and np.isnan(result['ratio'])
    frame.loc[0, 'OCSany2spe'] = 1.
    invalid = score(frame, np.arange(4), 'N', 'global')
    assert invalid['impossible_s'] == 1 and np.isnan(invalid['odds_gain'])
    assert np.isnan(log_change(np.ones(2), np.array([0., 1.]), np.ones(2)))
    rows = []
    for g, raw in enumerate([-1., 0., 2.]):
        for base in BASES:
            for model in ['none', *MODELS]:
                gain = raw if model == 'global+contact' else 0.
                rows.append(dict(dataset=str(g), subset='all', baseline=base, model=model, observed_n=g + 1,
                                 count_gain=gain, allocation_gain=gain, odds_gain=gain, abs_log_ratio=3. - gain))
    metrics = [r for r in paired(pd.DataFrame(rows), draws=2000)
               if r['candidate'] == 'global+contact' and r['control'] == 'global']
    assert len(metrics) == 4 * len(BASES)
    for r in metrics:
        np.testing.assert_allclose([r['mean'], r['median'], r['weighted']], [1./3, 0., 5./6])
        assert r['low'] <= 0 <= r['high'] and r['wins'] == r['ties'] == 1
    print('Zero counts, proper scores and equal-gene bootstrap checks passed.')


if __name__ == '__main__':
    import sys
    checks()
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        frame = pd.DataFrame([row for g in ['PEPC', 'PGK'] for row in summarize_gene(g, root / (g + '-pred'))])
        assert len(list(paired(frame, draws=500))) == 384
        print('Both development datasets summarized.')
