"""Validate sufficient statistics, derivatives and fitted coefficients from raw cell probabilities."""
import numpy as np
from scipy.optimize import minimize

from compose import COLUMNS, MODELS, Fold, compress, percentile, site_features
from learn import LIMIT, PENALTY, Sample, indices, optimize


def sample(seed, theta=None):
    rng = np.random.default_rng(seed)
    y, b = rng.exponential(size=(2, 14, 20))
    folds = []
    for group in np.array_split(rng.permutation(len(y)), 3):
        f = Fold(group, rng.uniform(-.5, .5, size=(20, len(COLUMNS))), rng.random((len(group), 20)) > .2)
        folds.append(f)
        if theta is not None:
            proposed = b[group] * np.where(f.active, np.exp(f.x @ theta), 1.)
            y[group] = proposed / proposed.sum() * rng.uniform(.5, 2.)
    return y, b, folds


def direct(beta, cases, columns, omit, penalty=PENALTY):
    losses = []
    for i, (y, b, folds) in enumerate(cases):
        if i == omit:
            continue
        value = 0.
        for f in folds:
            logtilt = np.where(f.active, f.x[:, columns] @ beta, 0.)
            original = b[f.ids] / b[f.ids].sum()
            new = original * np.exp(logtilt)
            value -= (y[f.ids] * np.log(new / new.sum() / original)).sum()
        losses.append(value / y.sum())
    return np.mean(losses) + .5 * penalty * beta @ beta


def aggregated(cases):
    return Sample.pool([compress(y, {'codon': b}, folds) for y, b, folds in cases], 'codon')


def check_fit():
    cases = [sample(k) for k in range(4)]
    pool = aggregated(cases)
    rng = np.random.default_rng(133)
    for j, name in enumerate(MODELS):
        columns = indices(name)
        omit = j % 5 - 1
        objective = pool.objective(columns, omit)
        test = rng.normal(size=len(columns))
        value, gradient = objective(test)
        np.testing.assert_allclose(value, direct(test, cases, columns, omit), atol=1.e-13)
        step = 2.e-5 * np.eye(len(test))
        finite = [(direct(test + h, cases, columns, omit) - direct(test - h, cases, columns, omit)) / 4.e-5
                  for h in step]
        np.testing.assert_allclose(gradient, finite, atol=1.e-9, rtol=1.e-8)
        beta, gain, _ = optimize(objective, len(columns))
        other = minimize(direct, np.zeros_like(test), args=(cases, columns, omit), method='SLSQP',
                         bounds=[(-LIMIT, LIMIT)] * len(test), options={'ftol': 1.e-13})
        assert other.success
        np.testing.assert_allclose(-gain, other.fun, rtol=0., atol=1.e-11)
        if omit >= 0:
            changed = cases.copy()
            changed[omit] = sample(214 + j)
            after = aggregated(changed).objective(columns, omit)
            np.testing.assert_allclose(after(test)[0], value, atol=1.e-14)
            np.testing.assert_allclose(after(test)[1], gradient, atol=1.e-14)
            np.testing.assert_allclose(optimize(after, len(test))[0], beta, atol=1.e-9, rtol=1.e-8)

    for cols in [indices('VAPZs'), indices('VS'), indices('P')]:
        target = np.linspace(-.8, 1., len(cols))
        theta = np.zeros(len(COLUMNS))
        theta[cols] = target
        observed = aggregated([sample(k, theta) for k in range(6)])
        solved, _, _ = optimize(observed.objective(cols, penalty=0.), len(cols))
        np.testing.assert_allclose(solved, target, atol=1.e-7, rtol=1.e-7)
    # A planted effect beyond the allowed range reaches the correct boundary.
    theta = np.array([3., 0., 0., 0., 0., 0.])
    boundary, _, _ = optimize(aggregated([sample(915, theta)]).objective([0]), 1)
    np.testing.assert_allclose(boundary, [LIMIT], atol=1.e-13)
    assert optimize(None, 3)[0].tolist() == [0., 0., 0.]


def check_features():
    tied = percentile(np.array([1., 1., 3., 4., 7.]), np.array([True] * 4 + [False]))
    np.testing.assert_allclose(tied, [-.25, -.25, .125, .375, 0.])
    rng = np.random.default_rng(841)
    tv = rng.random((20, 25))
    valid = rng.random(tv.shape) > .2
    train = np.arange(len(tv)) < 10
    use = valid[train].any(axis=0)
    means = rng.uniform(-.2, .2, size=(2, 25))
    packing = rng.normal(size=25)
    others = [means, use, packing, rng.permutation(packing)]
    x = site_features(tv, valid, train, *others)
    tv[~train] = 0.
    valid[~train] = False
    np.testing.assert_array_equal(x, site_features(tv, valid, train, *others))
    np.testing.assert_allclose(x[:, indices('VAPZs')[-1]], means[1] * 4.)
    assert all(len(set(indices(m))) == len(indices(m)) for m in MODELS)


if __name__ == '__main__':
    check_features()
    check_fit()
    print('Checked compressed likelihood, scalar gradients, SLSQP, unseen proteins and planted coefficients.')
