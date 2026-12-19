"""Equalize exchange curvature or remove the sum penalty before adding neighbors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exact_exchange import LIMITS, NAMES, PENALTY, optimum, panel_gradient, prepare
from fit_exchange import BASES, HERE, sample

TERMS = ['C', 'L', 'R']
CASES = {'scaled': (True, PENALTY), 'unpenalized': (False, 0.), 'both': (True, 0.)}
NUMERIC = ['limit', 'scale', 'penalty', 'single', 'feasible', 'G', 'standardized', 'coefficient', 'gap']


def adjustment(training, term):
    h = training[['curvature_G', 'curvature_' + term]].dropna().mean().to_numpy()
    if not np.isfinite(h).all() or (h <= 0.).any():
        raise ValueError('Undefined exchange scale.')
    return np.sqrt(h[0] / h[1])


def entrants(training, previous):
    """Evaluate profile derivatives at C=0 using the archived penalized G-only optimum."""
    for row in previous.itertuples():
        keep = training if row.omitted == 'none' else training.drop(index=row.omitted)
        factor = adjustment(keep, 'C')
        cost = PENALTY * row.single
        price = max(0., row.gradient_G) if row.single == row.limit else 0.
        np.testing.assert_allclose(row.gradient_C - price, row.feasible_C, rtol=1.e-12, atol=1.e-15)
        gain = factor * (row.gradient_C + cost) - cost - price
        yield dict(baseline=row.baseline, omitted=row.omitted, limit=row.limit, scale=factor, feasible=gain,
                   enters=int(gain > 0.))


def transformed(original, factor, penalty):
    def gradient(g, c, omit=None):
        u, v = original(g, factor * c, omit)
        return np.array([u, v * factor]) - penalty * (g + c)
    return gradient


def train(root, baseline, audit, genes, term, old):
    blocks = prepare(root, baseline, audit, genes, term)
    unpenalized = panel_gradient(blocks, penalty=0.)
    scale = adjustment(audit, term)
    for limit in LIMITS:
        previous = old[old.limit == limit].iloc[0]
        for case, (transform, penalty) in CASES.items():
            factor = scale if transform else 1.
            gradient = transformed(unpenalized, factor, penalty)
            result = optimum(gradient, None, limit)
            if penalty:
                np.testing.assert_allclose(result['single'], previous.single, rtol=1.e-12, atol=1.e-14)
                if term == 'C':
                    expected, = entrants(audit, old[old.limit == limit])
                    np.testing.assert_allclose(result['feasible_C'], expected['feasible'], atol=1.e-14)
            slope = result['C'] * factor
            yield dict(baseline=baseline, term=term, limit=limit, case=case, scale=factor, penalty=penalty,
                       single=result['single'], feasible=result['feasible_C'], G=result['G'],
                       standardized=result['C'], coefficient=slope, gap=result['gap'])
            print(baseline, term, limit, case, result['G'], slope, flush=True)


def parameters(frame):
    """Build full-dimensional prediction coefficients in the original units."""
    weights = {key: {} for key in BASES}
    expected = pd.MultiIndex.from_product([BASES, TERMS, LIMITS, CASES])
    index = frame.set_index(['baseline', 'term', 'limit', 'case']).index
    if not index.is_unique or set(index) != set(expected):
        raise ValueError('Incomplete scaling comparison.')
    for row in frame.itertuples():
        group = weights[row.baseline]
        prefix = f'{row.case}_{int(row.limit)}_G'
        match, penalty = CASES[row.case]
        values = [row.scale, row.single, row.G, row.standardized, row.coefficient, row.gap]
        if (not np.isfinite(values).all() or min(values[:-1]) < 0. or row.scale <= 0.
                or row.penalty != penalty or (not match and row.scale != 1.) or abs(row.gap) > 1.e-11
                or row.single > row.limit or row.G + row.standardized > row.limit + 1.e-12
                or not np.isfinite(row.feasible)):
            raise ValueError('Invalid exchange weights.')
        np.testing.assert_allclose(row.coefficient, row.scale * row.standardized, rtol=1.e-13, atol=1.e-15)
        anchor = np.zeros(len(NAMES))
        anchor[0] = row.single
        if prefix in group:
            np.testing.assert_allclose(group[prefix], anchor, rtol=1.e-13, atol=1.e-15)
        else:
            group[prefix] = anchor
        beta = np.zeros(len(NAMES))
        beta[0], beta[NAMES.index(row.term)] = row.G, row.coefficient
        if not row.coefficient:
            np.testing.assert_allclose(beta, anchor, rtol=1.e-13, atol=1.e-15)
        group[prefix + row.term] = beta
    return weights


def load_weights(path):
    return parameters(pd.read_table(path, converters={k: float for k in NUMERIC}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    training = pd.read_table(HERE / 'exchange_training.tsv')
    exact = pd.read_table(HERE / 'exact_exchange.tsv')
    genes, _ = sample('enzymes')
    rows, omissions = [], []
    for label in BASES:
        audit = training[training.baseline == label].set_index('dataset')
        earlier = exact[exact.baseline == label]
        if sorted(audit.index) != genes or sorted(earlier.omitted) != sorted(['none', *genes] * len(LIMITS)):
            raise ValueError('Unexpected training panel.')
        omissions.extend(entrants(audit, earlier))
        for term in TERMS:
            rows.extend(train(args.root, label, audit, genes, term, earlier[earlier.omitted == 'none']))
    table = pd.DataFrame(rows)
    coefficients = parameters(table)
    for filename, data in [('scale_weights', table), ('scale_omissions', pd.DataFrame(omissions))]:
        data.to_csv(args.out / (filename + '.tsv'), sep='\t', index=False, float_format='%.17g')
    repeated = load_weights(args.out / 'scale_weights.tsv')
    for label, rules in coefficients.items():
        for name, value in rules.items():
            np.testing.assert_array_equal(repeated[label][name], value)


if __name__ == '__main__':
    main()
