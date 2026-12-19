"""Change the alphabet of a parental predictor without changing the definition of a match."""
import numpy as np

from csubst.genetic_code import get_codon_table
from csubst.recoding_config import RECODING_SCHEMES
from fit_varying import calibrate
from calibration import features
from slopes import fixed_sum

ORDER = tuple(sorted({aa for aa, _ in get_codon_table(1) if aa != '*'}))
DAYHOFF = RECODING_SCHEMES['dayhoff6']
SCRAMBLED = np.random.default_rng(849700).permutation(len(ORDER))
SINGLE = ['global', 'contact', 'six_global', 'six_contact']
SWAPS = {'fixed20': ('global', 'contact'), 'fixed6': ('global', 'six_contact'),
         'linear6': ('global', 'six_sequence'), 'random6': ('global', 'six_shuffle'),
         'other6': ('global', 'six_global'), 'letters6': ('global', 'scrambled'),
         'both6': ('six_global', 'six_contact')}
MODELS = ['raw', *SINGLE, *SWAPS]


def aggregate(parent, order=ORDER, *, random=False):
    """Sum posterior mass in each class, retaining missing rows and column semantics."""
    if parent.ndim != 3 or parent.shape[-1] != len(order) or tuple(sorted(order)) != ORDER:
        raise ValueError('Expected one column per standard amino acid.')
    if not np.isfinite(parent).all() or (parent < 0.).any():
        raise ValueError('Invalid parental probabilities.')
    projection = np.array([[aa in group for group in DAYHOFF] for aa in ORDER], dtype=float)
    if not (projection.sum(axis=1) == 1.).all():
        raise ValueError('Overlapping or incomplete amino-acid classes.')
    if random:
        projection = projection[SCRAMBLED]
    grouped = parent @ projection[[ORDER.index(aa) for aa in order]]
    np.testing.assert_allclose(grouped.sum(axis=2), parent.sum(axis=2), rtol=1.e-12, atol=1.e-15)
    return grouped


def predictors(parent, pairs, edges, order=ORDER):
    maps = features(parent, pairs, edges)
    grouped = features(aggregate(parent, order), pairs, edges)
    for key, reduced in grouped.items():
        np.testing.assert_array_equal(reduced < 0., maps[key] < 0.)
        if (reduced > maps[key] + 1.e-12).any():
            raise ArithmeticError('Grouping increased parental divergence.')
        maps['six_' + key] = reduced
    maps['scrambled'] = features(aggregate(parent, order, random=True), pairs, edges)['contact']
    np.testing.assert_array_equal(maps['scrambled'] < 0., maps['global'] < 0.)
    return maps


def fitted(y, b, train):
    """All replacements start at exactly the fitted slope of their global reference."""
    single = {}
    for name in SINGLE:
        model = calibrate(y, b, [train[name]])
        single[name] = model
        yield name, [name], model, model.beta[0], 0.
    for name, (key, term) in SWAPS.items():
        base = single[key]
        total = base.beta[0]
        fit = fixed_sum(y, b, [train[key], train[term]], total)
        np.testing.assert_allclose(fit.beta.sum(), total, rtol=1.e-13, atol=1.e-15)
        if fit.beta[1] == 0.:
            yield name, [key], base, total, 0.
        else:
            yield name, [key, term], fit, total, fit.beta[1]


def predict(y, b, maps, train, test):
    """Return held-out pair by site N means and the slope assigned to the alternative."""
    if not train.any() or not test.any() or (train & test).any():
        raise ValueError('Expected nonempty disjoint training and test samples.')
    background = {k: v[train] for k, v in maps.items()}
    focal = b[test]
    for name, terms, fit, total, local in fitted(y[train], b[train], background):
        values = focal * fit.factors([maps[k][test] for k in terms])
        yield name, values, total, local
