"""A shape-only diagnostic that preserves the pooled N expectation of each scored fold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from empirical import REGULAR, TERMINAL
from empirical_scores import COMPARISONS
from apply_model import METHODS
from scores import paired, score
from stratified import contrast

HERE = Path(__file__).resolve().parent


def preserve(base, candidate, groups):
    """Keep the original mass per held-out set, without using its observed matches."""
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in (base, candidate)):
        raise ValueError('Expected finite nonnegative counts.')
    target = np.bincount(groups, weights=base)
    current = np.bincount(groups, weights=candidate)
    if ((target > 0) & (current == 0)).any():
        raise ValueError('A positive background mass cannot be restored by multiplication.')
    factors = np.divide(target, current, out=np.ones_like(target), where=current > 0)
    adjusted = candidate * factors[groups]
    np.testing.assert_allclose(np.bincount(groups, weights=adjusted), target, rtol=1.e-11, atol=1.e-14)
    return adjusted


def rows(root, gene):
    regular = pd.read_table(root / gene / 'regular.tsv.gz')
    strict = pd.read_table(root / gene / 'strict.tsv.gz')
    for subset, bases, data in [('all', REGULAR, regular.copy()), ('terminal', REGULAR, regular[regular.terminal].copy()),
                                ('strict', TERMINAL, strict)]:
        band = np.searchsorted(data.dist_bl.quantile([.25, .5, .75]).to_numpy(), data.dist_bl)
        _, groups = np.unique(data[['fold_a', 'fold_b']].to_numpy(), axis=0, return_inverse=True)
        for base in bases:
            previous = score(data, band, base, 'none')
            yield dict(dataset=gene, subset=subset, **previous)
            for model in METHODS:
                key = f'{base}:{model}'
                raw = contrast(data, base, model)
                data[key] = preserve(data[base].to_numpy(), data[key].to_numpy(), groups)
                check = contrast(data, base, model)
                np.testing.assert_allclose(raw['log_ratio'], check['log_ratio'], rtol=1.e-9, atol=1.e-10)
                result = score(data, band, base, model)
                np.testing.assert_allclose(result['expected_n'], previous['expected_n'], rtol=1.e-11)
                if model == 'intercept':
                    np.testing.assert_allclose(data[key], data[base], rtol=1.e-10, atol=1.e-14)
                    np.testing.assert_allclose(result['ratio'], previous['ratio'], rtol=1.e-10)
                    # This control is the baseline algebraically. Leave no floating point wins.
                    result = {**previous, 'model': 'intercept'}
                yield dict(dataset=gene, subset=subset, **result)


def check():
    base = np.array([1., 3., 4., 4., 0.])
    groups = np.array([0, 0, 1, 1, 2])
    factors = np.array([2., 4., .5, 1., 2.])
    scaled = preserve(base, base * factors, groups)
    np.testing.assert_allclose(scaled, [4./7, 24./7, 8./3, 16./3, 0.])
    np.testing.assert_allclose(preserve(base, base * np.array([8., .5, 0.])[groups], groups), base)
    try:
        preserve(base, np.zeros_like(base), groups)
    except ValueError:
        return
    raise AssertionError('Scale control accepted a missing denominator.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    check()
    manifest = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv')
    genes = ['PEPC', 'PGK'] if args.controls else manifest[manifest.status == 'included'].gene.to_list()
    stats = pd.DataFrame([r for g in genes for r in rows(args.root, g)])
    args.out.mkdir()
    stats.to_csv(args.out / 'preserved.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    if args.controls:
        print(stats[(stats.subset == 'all') & stats.model.isin(['none', 'global', 'contact', 'sequence'])][
            ['dataset', 'baseline', 'model', 'ratio', 'count_gain', 'allocation_gain']].round(5).to_string(index=False))
    else:
        comparisons = pd.DataFrame(paired(stats, contrasts=COMPARISONS, baselines=[*REGULAR, *TERMINAL]))
        comparisons.to_csv(args.out / 'preserved_contrasts.tsv', sep='\t', index=False,
                           na_rep='NA', float_format='%.10g')
