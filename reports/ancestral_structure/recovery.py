"""Apply frozen varying-slope coefficients to the same focal cells used for attenuation."""
from functools import lru_cache

import numpy as np

from apply_varying import RULES
from fit_varying import NAMES, SMOOTH_SLOPES, Background, coefficients, load_weights
from coupling import allocation_gain


@lru_cache(maxsize=1)
def shared():
    return {'common': load_weights('none'), 'smooth': load_weights('none', SMOOTH_SLOPES, smooth=True)}


def augment(label, y, b, g, train, fold, totals, gains, params):
    """Keep the original global slope and independently verify the common profile."""
    background = Background.prepare(params['raw_slope'], fold.x, b[train], g[train])
    u, h = background.moments(y[train])
    ids = fold.ids
    p, x = b[ids], g[ids]
    base = background.predict(np.zeros(len(NAMES)), p, x)
    np.testing.assert_allclose(base.sum(axis=1), totals['global'], atol=1.e-14, rtol=1.e-12)
    np.testing.assert_allclose(allocation_gain(y[ids], p, base), gains['global'], atol=1.e-12)
    for rule, models in RULES.items():
        for model in models:
            theta = coefficients(u, h, model) if rule == 'local' else shared()[rule][label][model]
            pred = background.predict(theta, p, x)
            name = rule + '_' + model
            totals[name] = pred.sum(axis=1)
            gains[name] = allocation_gain(y[ids], p, pred)
    for key in ['VAP', 'VAS']:
        for estimates in [totals, gains]:
            np.testing.assert_array_equal(estimates['common_' + key], estimates['common_VA'])
