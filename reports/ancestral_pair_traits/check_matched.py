"""Verify paired predictions, degenerate supports and exclusion of the focal observations."""
import numpy as np
import pandas as pd

from apply_pairs import apply_pairs, frozen_pairs
from evaluate_matched import ERRORS, FITS, SCORES, adjusted, effects, frequencies
from matched_refits import BASES, DIRECTIONS, Fold, PROFILES, predict, verify


def invalid(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected rejection of an invalid rank or shape.')


def simulated(rng):
    for i in range(12):
        cells = (43, 37)
        test = rng.random(cells[0]) < .5
        g = rng.random(cells)
        mask = rng.random(cells) < .7
        g[~mask] = -1.
        b = {key: rng.random(cells) for key in BASES}
        for row in b.values():
            row[0] = 0.
        x = rng.uniform(-.5, .5, (cells[1], 6))
        y = rng.exponential(size=cells)
        y[0] = 0.
        if i == 0:
            mask.fill(False)
        elif i == 1:
            y[~test] = 0.
        elif i == 2:
            y[test] = 0.
            for row in b.values():
                row[test] = 0.
        fold = Fold(np.flatnonzero(test), x, mask[test])
        yield y, b, test, g, mask, fold


def numerical():
    rng = np.random.default_rng(834281)
    weights = frozen_pairs()
    omitted = frozen_pairs('ALDOA')
    for label in BASES:
        assert not np.array_equal(weights[label]['VAP'], omitted[label]['VAP'])
    for y, b, test, g, mask, fold in simulated(rng):
        start = {k: row[test].sum(axis=1) for k, row in b.items()}
        before = predict(start.copy(), y, b, test, g, mask, fold)
        verify(before)
        y[test] *= rng.exponential(size=y[test].shape)
        after = predict(start.copy(), y, b, test, g, mask, fold)
        for key in before:
            if '/allocation/' not in key:
                np.testing.assert_array_equal(before[key], after[key])
        for label in BASES:
            for profile in PROFILES:
                prefix = label + '/' + ('raw_' if profile == 'raw' else '')
                a = start[label] if profile == 'raw' else before[label + '/global']
                x = before[prefix + 'features']
                for name in DIRECTIONS:
                    beta = weights[label][name]
                    if profile == 'raw':
                        z = fold.x[:, :4] @ beta
                        eta = np.array([v @ np.where(m, z, 0.) / v.sum() if v.sum() else 0.
                                        for v, m in zip(b[label][test], mask[test], strict=True)])
                        np.testing.assert_allclose(x @ beta, eta, atol=1.e-13)
                    proposal = a * np.exp(x @ beta)
                    if a.sum():
                        proposal *= a.sum() / proposal.sum()
                    np.testing.assert_allclose(before[prefix + 'pair_' + name], proposal,
                                               rtol=1.e-12, atol=1.e-14)
    x = fold.x.copy()
    x[0, 1] = np.nan
    invalid(lambda: apply_pairs(b[label][test], fold.active, x, weights[label]))
    invalid(lambda: apply_pairs(b[label][test], mask, fold.x, weights[label]))
    invalid(lambda: apply_pairs(-b[label][test], fold.active, fold.x, weights[label]))
    invalid(lambda: frozen_pairs('unknown'))
    print('Verified 144 pair predictions, empty counts and invariance to focal outcomes.')


def interactions():
    """Compare the interaction with direct resampling, including nonshared missingness."""
    rng = np.random.default_rng(834283)
    n = 16
    records, masses, values = [], {}, {}
    for fit in FITS:
        masses[fit] = rng.exponential(size=n)
        for reference in PROFILES:
            for method in [reference, *adjusted(reference)]:
                x = rng.normal(size=n)
                if method == 'pair_VAP':
                    x[1 if fit == 'single' else 4] = np.nan
                values[fit, method] = x
                records.append(pd.DataFrame(dict(seed=np.arange(n), fit=fit, distance='inferred',
                                                 model=method, level=1., mass=masses[fit],
                                                 **{k: x for k in [*ERRORS, *SCORES]})))
    w = frequencies(n, np.random.default_rng(82739), 5000)
    selected = np.random.default_rng(82739).integers(n, size=(5000, n))
    frame = pd.concat(records).sample(frac=1., random_state=82737)
    tested = pd.DataFrame(effects(frame, w))
    query = tested[(tested.model == 'pair_VAP') & (tested.control == 'pair_VA')]
    for row in query.itertuples():
        direct = {f: values[f, 'pair_VAP'] - values[f, 'pair_VA'] for f in FITS}
        if row.fit not in FITS:
            for x in direct.values():
                x[[1, 4]] = np.nan
        fitted = {}
        ids = np.vstack([np.arange(n), selected])
        for fit, x in direct.items():
            if row.metric in ERRORS:
                fitted[fit] = -np.nanmean(x[ids], axis=1)
            else:
                valid = np.isfinite(x[ids])
                totals = np.nansum(x[ids], axis=1)
                fitted[fit] = totals / np.where(valid, masses[fit][ids], 0.).sum(axis=1)
        expected = fitted.get(row.fit, fitted['four'] - fitted['single'])
        assert row.undefined == (1 if row.fit in FITS else 2)
        np.testing.assert_allclose([row.gain, row.low, row.high],
                                   [expected[0], *np.quantile(expected[1:], [.025, .975])], atol=1.e-12)
    assert len(query) == 12
    print('Verified paired changes and interactions for errors and scores with incomplete replicates.')


if __name__ == '__main__':
    numerical()
    interactions()
