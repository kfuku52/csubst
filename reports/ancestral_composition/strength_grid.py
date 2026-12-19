"""Hold the background strength fixed while attenuating global and local effects separately."""
import numpy as np

from predict_shrinkage import MODELS, BackgroundFit
from predict_all_sites import moved
from coupling import allocation_gain

DIRECT = ['pair_VA', 'pair_VAP']
EXTRA = [prefix + name for prefix in ['local_', 'slope_'] for name in DIRECT]
ALL = ['raw', *MODELS, *EXTRA]


def estimates(y, b, g, valid, train, fold, weights):
    if train[fold.ids].any():
        raise ValueError('Shared background and focal pairs.')
    fit = BackgroundFit.fit(y[train], b[train], g[train], valid[train], fold.x, weights)
    focal = b[fold.ids]
    obs = y[fold.ids]
    totals, gains = {'raw': focal.sum(axis=1)}, {'raw': np.zeros(len(obs))}
    weak = fit.scale(weights)
    for prefix, slope, regular, crossed, other in [('', fit.raw, weights, 'local_', weak),
                                                  ('damped_', fit.damped, weak, 'slope_', weights)]:
        profile = focal * slope.factors([g[fold.ids]])
        prior = prefix + 'global'
        totals[prior] = profile.sum(axis=1)
        gains[prior] = allocation_gain(obs, focal, profile)
        for name, coefs in [(prefix, regular), (crossed, {k: other[k] for k in DIRECT})]:
            for model, values, matrix in moved(profile, fold, coefs):
                key = name + model
                totals[key] = values
                gains[key] = gains[prior] if matrix is None else allocation_gain(obs, focal, matrix)
                if name in ('local_', 'damped_') and fit.h == 0.:
                    np.testing.assert_allclose(values, totals[prior], rtol=1.e-12, atol=1.e-14)
    if set(totals) != set(ALL):
        raise ValueError('Incomplete attenuation comparison.')
    return totals, gains, fit.parameters()
