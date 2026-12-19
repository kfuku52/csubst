"""Cross-check the refit summary on known band errors and paired seed samples."""
import numpy as np
import pandas as pd

from evaluate_refits import ESTIMATORS, frequencies, metrics, scores, shifts


def check():
    rng = np.random.default_rng(97753)
    band = np.repeat(np.arange(4), 30)
    errors = np.array([.25, .33, -.91, .14])
    rows = []
    for i in range(24):
        a, b = rng.exponential(size=(2, len(band)))
        trend = rng.normal()
        n = a * np.exp(trend * band)
        truth = np.column_stack([np.arange(1, len(a)+1), a, b, n])
        exact = metrics(n, b, a, b, truth, band)
        np.testing.assert_allclose([exact[k] for k in ['level_error', 'contrast_error', 'profile_error']],
                                   0., atol=1.e-12)
        relative = errors * rng.normal()
        tilted = a * np.exp(relative[band])
        tilted *= a.sum() / tilted.sum()
        wrong = metrics(n, b, tilted, b, truth, band)
        np.testing.assert_allclose([wrong['level_error'], wrong['contrast_error'], wrong['profile_error']],
                                   [0., abs(relative[-1]-relative[0]), relative.std()], atol=1.e-12)
        for name in ESTIMATORS:
            m = exact if name == 'split_VAP' else wrong
            rows.append(dict(seed=i, model=name, mass=n.sum(), count_gain=0., allocation_gain=0.,
                             distance='inferred', **m))
    zero = n.copy()
    zero[band == 0] = 0.
    missing = metrics(zero, b, a, b, truth, band)
    assert np.isnan(missing['contrast_error']) and np.isnan(missing['profile_error'])
    assert np.isfinite(missing['level_error'])

    frame = pd.DataFrame(rows).sample(frac=1., random_state=992)
    w = frequencies(24, np.random.default_rng(82341), 5000)
    estimates = pd.DataFrame(scores(frame, w))
    sampled = np.random.default_rng(82341).integers(24, size=(5000, 24))
    selected = frame[frame.model == 'global'].sort_values('seed')
    for key in ['contrast_error', 'profile_error']:
        valid = ((estimates.model == 'split_VAP') & (estimates.control == 'global') & (estimates.metric == key))
        row, = estimates[valid].itertuples()
        values = selected[key].to_numpy()
        limits = np.quantile(values[sampled].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([row.gain, row.low, row.high], [values.mean(), *limits], atol=1.e-12)
    paired = pd.concat([selected.assign(arm='drift'), selected.assign(arm='signal',
                         target_contrast=selected.target_contrast + .2, contrast=selected.contrast + .15)])
    delta = pd.DataFrame(shifts(paired, w)).set_index('metric').loc['contrast']
    np.testing.assert_allclose(delta[['recovered', 'target', 'bias', 'low', 'high']],
                               [.15, .2, -.05, -.05, -.05], atol=1.e-12)
    print('Verified target ratios, pooled invariance, undefined bands, signal bias and paired intervals.')


if __name__ == '__main__':
    check()
