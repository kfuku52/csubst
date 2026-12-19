"""Repeat prespecified comparisons after numerical checks, without dropping the primary results."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scores import paired

HERE = Path(__file__).resolve().parent
PRIMARY = [('contact', 'none'), ('global', 'none'), ('global+contact', 'global')]
STANDARD = [('decay_contact', 'none'), ('decay_global', 'none'), ('decay_global+contact', 'decay_global'),
            ('bounded_contact', 'bounded_global'), ('odds_decay_global+contact', 'odds_decay_global'),
            ('odds_bounded_global+contact', 'odds_bounded_global')]
KEYS = ['dataset', 'subset', 'baseline', 'model']


def contrasts(frame, group, precision):
    if frame.duplicated(KEYS).any():
        raise ValueError('Scores must be unique within a condition.')
    batches = []
    for rule, methods, subset in [('primary', PRIMARY, frame.subset == 'all'),
                                  ('standard', STANDARD, frame.subset != 'all')]:
        data = frame[subset]
        result = pd.DataFrame(paired(data, contrasts=methods, baselines=list(data.baseline.unique())))
        result = result[(result.metric != 'allocation_gain') | ~result.candidate.str.startswith('odds_')]
        batches.append(result.assign(study=rule, panel=group, precision=precision))
    return pd.concat(batches, ignore_index=True)


def reference(summary, standard):
    primary = pd.read_table(summary / 'genes.tsv')
    primary = primary[(primary.subset == 'all') & (primary.baseline == 'N')]
    models = pd.concat([pd.read_table(standard / (k + '.tsv')) for k in ['genes', 'odds_genes']])
    models = models[models.subset == 'non_sister']
    return pd.concat([primary, models], ignore_index=True)


def verify(original, recomputed):
    common = ['subset', 'baseline', 'candidate', 'control', 'metric']
    source = original.set_index(common)
    check = recomputed.set_index(common)
    if not source.index.is_unique or not check.index.is_unique:
        raise ValueError('Duplicate comparison in sensitivity check.')
    keys = ['genes', 'undefined', 'mean', 'low', 'high', 'median', 'weighted']
    # The source summaries used the input tables before decimal formatting.
    np.testing.assert_allclose(source.loc[check.index, keys].to_numpy(), check[keys].to_numpy(),
                               rtol=1.e-8, atol=2.e-10, equal_nan=True)


def analyze(quality, summary, standard, precision=None):
    base = reference(summary, standard)
    panel = pd.read_table(HERE / 'manifest.tsv')
    genes = set(panel.loc[panel.status == 'included', 'gene'])
    if set(quality.gene) != genes or quality.gene.duplicated().any() or set(base.dataset) != genes:
        raise ValueError('The diagnostics must belong to the complete enzyme panel.')
    ok = (quality.nonfinite == 0) & (quality.warning_lines == 0)
    results = []
    for group, keep in [('all', genes), ('no_underflow', quality.gene[ok]),
                        ('no_rare_or_underflow', quality.gene[ok & (quality.rare_states == '-')])]:
        part = base[base.dataset.isin(keep)]
        result = contrasts(part, group, 'recorded')
        if group == 'all':
            tables = [pd.read_table(folder / (key + '.tsv')) for folder, key in
                      [(summary, 'contrasts'), (standard, 'contrasts'), (standard, 'odds_contrasts')]]
            verify(pd.concat(tables, ignore_index=True), result)
        results.append(result)
    if precision is not None:
        fresh = pd.read_table(precision / 'genes.tsv')
        diagnostics = pd.read_table(precision / 'precision.tsv')
        if set(fresh.dataset) != genes or set(diagnostics.dataset) != genes or diagnostics.dataset.duplicated().any():
            raise ValueError('Missing unrounded counts.')
        # No change of membership or assignment for the unfiltered re-score.
        matched = fresh[fresh.subset != 'at_least_one'].set_index(KEYS)
        old = base.set_index(KEYS).loc[matched.index]
        np.testing.assert_array_equal(old.pairs, matched.pairs)
        for col in ['observed_n', 'observed_s', 'expected_s']:
            np.testing.assert_allclose(old[col], matched[col], rtol=1.e-9, atol=1.e-10)
        cuts = fresh[(fresh.subset == 'at_least_one') & (fresh.model == 'none') &
                     (fresh.baseline == 'codon')].set_index('dataset')
        np.testing.assert_array_equal(cuts.pairs, diagnostics.set_index('dataset').loc[cuts.index].at_least_one)
        results.append(contrasts(fresh, 'all', 'unrounded'))
    return pd.concat(results, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quality', type=Path)
    parser.add_argument('summary', type=Path)
    parser.add_argument('standard', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--precision', type=Path)
    args = parser.parse_args()
    effects = analyze(pd.read_table(args.quality), args.summary, args.standard, args.precision)
    effects.to_csv(args.output, sep='\t', index=False, float_format='%.10g', na_rep='NA', mode='x')
    print(len(effects), 'sensitivity estimates verified.')
