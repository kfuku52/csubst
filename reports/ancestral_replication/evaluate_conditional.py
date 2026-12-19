"""Summarize gains within matched strata, checking the old site score before pooling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from conditional import GAMMA, HERE, MAPS, PANELS
from smooth import BASES
from scores import paired
from distance_profile import bounds, frequencies, weighted_mean

COMPARISONS = [('fold', 'none'), ('fold', 'fold_swap'), ('fold', 'gene'), ('gene', 'none'),
               ('gene', 'gene_swap'), ('fold_swap', 'none')]


def verify(panel, reference, scores):
    if panel == 'enzymes':
        ref = reference[(reference.subset == 'all') & (reference.gamma == GAMMA)]
        key = 'term'
    else:
        group = 'other' if panel == 'taxa' else 'proteins'
        ref = reference[(reference.subset == 'sites') & (reference.panel == group)]
        key = 'model'
    for suffix in ['', '_swap']:
        source = ref[ref[key] == 'background' + suffix].set_index('baseline').loc[list(BASES)]
        for normalization in ['fold', 'gene']:
            result = scores[scores.model == normalization + suffix].set_index('baseline').loc[list(BASES)]
            cols = ['pairs', 'observed_n', 'expected_n', 'allocation_gain']
            if normalization == 'gene':
                cols.extend(['count_gain', 'q1', 'q2', 'q3', 'q4'])
            np.testing.assert_allclose(source[cols], result[cols], rtol=1.e-9, atol=1.e-12, equal_nan=True)


def comparisons(frame, genes):
    weights = frequencies(len(genes), np.random.default_rng(91183), 10000)
    for label in BASES:
        one = frame[frame.baseline == label]
        for kind in MAPS:
            group = one[one.condition == kind].set_index('dataset').loc[genes]
            if len(group) != len(genes) or not (group.informative <= group.supported + 1.e-12).all():
                raise ValueError('Duplicate measurements or invalid mass within strata.')
            coverage = dict(supported=group.supported.mean(), informative=group.informative.mean())
            for control in ('none', 'swap'):
                d = group.actual.to_numpy()
                if control == 'swap':
                    d = d - group.swap.to_numpy()
                bootstrap = weighted_mean(weights, d)
                low, high = bounds(bootstrap)
                valid = d[np.isfinite(d)]
                yield dict(baseline=label, condition=kind, control=control, genes=len(valid),
                           undefined=len(d) - len(valid), wins=(valid > 0.).sum(), **coverage, gain=bootstrap[0],
                           low=low, high=high, median=np.median(valid) if len(valid) else np.nan)


def evaluate(panel, folder, reference, out):
    table = pd.read_table(HERE.parent / ('ancestral_' + panel) / 'manifest.tsv')
    genes = sorted(table.loc[table.status == 'included', 'gene'])
    all_scores, matched = [], []
    for gene in genes:
        scores = pd.read_table(folder / (gene + '.tsv'))
        conditions = pd.read_table(folder / (gene + '.conditional.tsv'))
        for data in [scores, conditions]:
            if set(data.dataset) != {gene} or set(data.panel) != {panel}:
                raise ValueError(f'Unexpected gene or panel in {gene}')
        verify(panel, pd.read_table(reference / (gene + '.tsv')), scores)
        all_scores.append(scores)
        matched.append(conditions)
    full = pd.concat(all_scores).assign(subset='all')
    pairs = pd.DataFrame(paired(full, contrasts=COMPARISONS, baselines=BASES))
    # The normalizer has no effect on allocation probabilities.
    comparisons_to_gene = (pairs.candidate == 'fold') & (pairs.control == 'gene')
    pairs = pairs[~(comparisons_to_gene & (pairs.metric == 'allocation_gain'))]
    conditional = pd.concat(matched)
    results = dict(profiles=full, comparisons=pairs, genes=conditional,
                   effects=pd.DataFrame(comparisons(conditional, genes)))
    out.mkdir()
    for name, data in results.items():
        data.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(data), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('folder', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    evaluate(args.panel, args.folder, args.reference, args.out)
