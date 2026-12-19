"""Common background calibration for tip-only recovery and empirical clade holdouts."""
from pathlib import Path
import sys

import numpy as np

from csubst import empirical_urn as urn, ete
from coupling import MAPS, allocation_gain, calibrate, components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
from prepare import urn_profiles
from prior import coincidence_factor

BASES = ('N_moment', 'codon', 'N_internal')
METHODS = ('intercept', *MAPS)


def leaf_ids(tree):
    return np.array([int(ete.get_prop(t, 'numerical_label')) for t in ete.iter_leaves(tree)])


def profiles(g, data, events, train):
    if not len(train):
        raise ValueError('No eligible branches for the N-only rate model.')
    rate, weight = urn.fit_site_rates(events[train], data.eligible[train])
    factors = coincidence_factor(rate, weight, events[train].sum())
    return urn_profiles(g, data, train, rate), factors, weight


def adjust(label, profiles, moment, pairs, y, s, es, maps, train, score):
    """Compute all methods on identical scored rows. Training uses only background margins."""
    base, gap = components(profiles, pairs, moment)
    scale, coefs = calibrate(base, gap, maps, train, (y.sum(axis=1), s, es))
    values = base[score]
    expected = values.sum(axis=1)
    # Do not impute a missing intercept. A missing value marks this control undefined.
    predictions = {label: expected, label + ':intercept': expected * scale}
    allocation = {label + ':intercept': np.zeros_like(expected)}
    coefficients = []
    for name, fit in coefs.items():
        new = values + fit.value * gap[score] * maps[name][score]
        key = f'{label}:{name}'
        predictions[key] = new.sum(axis=1)
        allocation[key] = allocation_gain(y[score], values, new)
        coefficients.append(dict(baseline=label, model=name, coefficient=fit.value,
                                 status=fit.status, scale=scale, target=fit.target))
    return predictions, allocation, coefficients
