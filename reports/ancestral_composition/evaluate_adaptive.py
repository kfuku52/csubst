"""Check fold-level strengths and compare the two approaches to adaptive site weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import COMPARISONS, DIRECTIONS, METHODS
from compose import BASES, registry
from apply_adaptive import FIXED
from evaluate_composition import contrast, validate
from conditional import PANELS


def fitted(genelist, params, result, panel):
    keys = ['dataset', 'baseline', 'model']
    folds = ['fold_a', 'fold_b']
    wanted = pd.MultiIndex.from_product([genelist, BASES, DIRECTIONS])
    if (set(params.panel) != {panel} or set(params.set_index(keys).index) != set(wanted)
            or params.duplicated(keys + folds).any()):
        raise ValueError('Unexpected adaptive fitting records.')
    if not ((params[['t', 'u']] >= 0.) & (params[['t', 'u']] <= 1.)).all().all():
        raise ValueError('Invalid coefficient.')
    if (params.loc[params.t == 0., 'u'] != 0.).any():
        raise ValueError('A zero tilt must preserve pair counts exactly.')
    target = result.set_index(keys)
    for name, group in params.groupby(keys):
        if group.pairs.sum() != target.loc[name, 'pairs']:
            raise ValueError('Incomplete test coverage.')
    for (base, model), rows in params.groupby(keys[1:]):
        for field in ['t', 'u']:
            for stage, subset in [('all', rows), ('site_active', rows[rows.t > 0.])]:
                if stage == 'site_active' and field == 't':
                    continue
                x = subset[field]
                yield dict(baseline=base, direction=model, coefficient=field, condition=stage, folds=len(x),
                           mean=x.mean(), median=x.median(), lower=(x == 0.).sum(), upper=(x == 1.).sum(),
                           interior=((x > 0.) & (x < 1.)).sum(), reporting_genes=subset.dataset.nunique())


def summarize(frame, genes):
    comparisons = pd.DataFrame(contrast(frame, genes, COMPARISONS))
    identical = (comparisons.model.str.startswith('split_') & (comparisons.metric == 'allocation_gain')
                 & (comparisons.control == comparisons.model.str.replace('split_', 'joint_', regex=False)))
    if identical.sum() != len(BASES) * 2:
        raise ValueError('Expected one paired joint/split check per baseline and VA or VAP direction.')
    np.testing.assert_allclose(comparisons.loc[identical, ['gain', 'low', 'high']], 0., atol=1.e-12)
    # Exclude deterministic comparisons of the same allocation.
    return comparisons[~identical]


def run(args):
    genes, _ = registry(args.panel)
    result = validate(pd.read_table(args.input / 'genes.tsv'), args.panel, genes, methods=[*FIXED, *METHODS])
    fit = pd.read_table(args.input / 'strengths.tsv')
    tables = dict(genes=result, strengths=pd.DataFrame(fitted(genes, fit, result, args.panel)),
                  contrasts=summarize(result, genes))
    if args.quality:
        quality = pd.read_table(args.quality)
        if sorted(quality.gene) != genes:
            raise ValueError('Incomplete quality table.')
        keep = sorted(quality.loc[quality[['nonfinite', 'warning_lines']].eq(0).all(axis=1), 'gene'])
        if keep and len(keep) < len(genes):
            tables['sensitivity'] = summarize(result[result.dataset.isin(keep)], keep)
    args.out.mkdir()
    for name, data in tables.items():
        data.to_csv(args.out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(data), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--quality', type=Path)
    run(parser.parse_args())
