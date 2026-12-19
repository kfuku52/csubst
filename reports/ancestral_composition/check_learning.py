"""Validate sufficient statistics, derivatives and fitted coefficients from raw cell probabilities."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from compose import BASES, COLUMNS, MODELS, Fold, compress, percentile, site_features
from evaluate_composition import COMPARISONS, contrast, validate
from learn import LIMIT, PENALTY, Sample, indices, optimize
from predict_composition import proposed, selections
from relaxed import EXPANDED, MAX_RATE, NAMES, expanded, segments, settings
from scores import paired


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


def check_relaxed():
    cases = [sample(k) for k in range(4)]
    blocks = [compress(y, {'codon': b}, folds) for y, b, folds in cases]
    for block in blocks:
        block['x'] = segments(block['x'])
    pool = Sample.pool(blocks, 'codon', width=len(NAMES))
    expanded_cases = [(y, b, expanded(folds)) for y, b, folds in cases]
    test = np.array([.5, .2, -.1, -.4, -.5, 0.])
    x = segments(np.column_stack([test, np.zeros((len(test), len(COLUMNS) - 1))]))
    np.testing.assert_allclose(x[:, -4:], [[0., 0., .25, .25], [0., 0., .2, 0.],
                                           [0., -.1, 0., 0.], [-.15, -.25, 0., 0.],
                                           [-.25, -.25, 0., 0.], [0., 0., 0., 0.]])

    for model, terms in EXPANDED.items():
        cols, bounds, penalties = settings(terms)
        loss = pool.objective(cols, 2, penalties)
        beta, gain, _ = optimize(loss, len(cols), limit=bounds)

        def value(z):
            return direct(z, expanded_cases, cols, 2, penalty=0.) + .5 * (z**2 @ penalties)

        other = minimize(value, np.zeros_like(beta), method='SLSQP', bounds=[(-x, x) for x in bounds],
                         options={'ftol': 1.e-13})
        assert other.success
        np.testing.assert_allclose(-gain, other.fun, rtol=0., atol=1.e-11)
        z = np.linspace(-1.2, .5, len(terms))
        steps = np.eye(len(terms)) * 2.e-5
        grad = [(value(z + h) - value(z - h)) / 4.e-5 for h in steps]
        np.testing.assert_allclose(loss(z)[1], grad, atol=1.e-10, rtol=1.e-8)
        if model.startswith('spline'):
            wide, _, p = settings(['V', *terms[4:]])
            chosen = np.r_[MAX_RATE, z[4:]]
            linear = pool.objective(wide, 2, p)(chosen)
            spl = loss(np.r_[[MAX_RATE] * 4, z[4:]])
            np.testing.assert_allclose(spl[0], linear[0], atol=1.e-13)
            np.testing.assert_allclose(np.r_[spl[1][:4].sum(), spl[1][4:]], linear[1], atol=1.e-13)


def check_scoring():
    y, b, folds = sample(338)
    rng = np.random.default_rng(209)
    beta = rng.normal(size=len(COLUMNS))
    pairs, allocation, value = proposed(b, y, folds, beta)
    count_change = y.sum(axis=1) @ np.log(pairs / b.sum(axis=1))
    np.testing.assert_allclose(count_change + allocation.sum(), value, atol=1.e-12)
    np.testing.assert_allclose(value / y.sum(), -direct(beta, [(y, b, folds)], list(range(len(beta))),
                                                       -1, penalty=0.), atol=1.e-12)
    for f in folds:
        np.testing.assert_allclose(pairs[f.ids].sum(), b[f.ids].sum(), rtol=1.e-12)
    table = []
    for gene, sign in [('one', -1.), ('none', 1.)]:
        for model in MODELS:
            coefficients = {k: sign if j in indices(model) else 0. for j, k in enumerate(COLUMNS)}
            table.append(dict(heldout=gene, baseline='codon', model=model, **coefficients))
    for panel in ['taxa', 'enzymes', 'replication']:
        expected = 1. if panel == 'replication' else -1.
        settings = dict(selections(pd.DataFrame(table), panel, 'one', 'codon'))
        np.testing.assert_array_equal(settings['fixed'], [0., 0., 0., 0., -1., 0.])
        np.testing.assert_array_equal(settings['VAP'], [expected, expected, expected, 0., 0., 0.])


def check_contrasts():
    rng = np.random.default_rng(393)
    genes = list('ABCDE')
    rows = []
    for i, gene in enumerate(genes):
        for base in BASES:
            for model in ['none', 'fixed', *MODELS]:
                q = rng.exponential(size=4)
                if i == 0 and model == 'VAP':
                    q[0] = 0.
                count, allocation, odds = rng.normal(size=3) if model != 'none' else np.zeros(3)
                if i == 2:
                    odds = np.nan
                rows.append(dict(panel='enzymes', subset='all', dataset=gene, baseline=base, model=model,
                                 count_gain=count, allocation_gain=allocation, odds_gain=odds,
                                 joint_gain=count + allocation, observed_n=i+1., expected_n=i+2.,
                                 observed_s=i+3., expected_s=i+4., pairs=10*i+1,
                                 q1=q[0], q2=q[1], q3=q[2], q4=q[3],
                                 abs_log_ratio=abs(np.log(q[0]/q[3])) if q[0] else np.nan))
    # Permuting the input order must not alter paired bootstrap draws.
    frame = validate(pd.DataFrame(rows).sample(frac=1., random_state=730), 'enzymes', genes)
    logs = np.log(frame[['q1', 'q2', 'q3', 'q4']].replace(0., np.nan))
    np.testing.assert_allclose(frame.profile_rms, logs.std(axis=1, ddof=0, skipna=False), equal_nan=True)
    direct = pd.DataFrame(paired(frame, contrasts=COMPARISONS, baselines=BASES))
    vector = pd.DataFrame(contrast(frame, genes))
    for row in direct.itertuples():
        use = ((vector.baseline == row.baseline) & (vector.model == row.candidate)
               & (vector.control == row.control) & (vector.metric == row.metric))
        item, = vector[use].itertuples()
        assert (item.valid, item.undefined, item.wins) == (row.genes, row.undefined, row.wins)
        np.testing.assert_allclose([item.gain, item.low, item.high, item.median],
                                   [row.mean, row.low, row.high, row.median], atol=1.e-13)
    for invalid in [frame.iloc[:-1], pd.concat([frame, frame.iloc[[-1]]])]:
        try:
            validate(invalid, 'enzymes', genes)
        except ValueError:
            continue
        raise AssertionError('Incomplete or repeated rows must fail.')


if __name__ == '__main__':
    check_features()
    check_fit()
    check_relaxed()
    check_scoring()
    check_contrasts()
    print('Verified likelihood, derivatives, optima, exclusions, score identities and paired intervals.')
