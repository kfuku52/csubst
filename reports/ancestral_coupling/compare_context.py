"""Compare joint parental agreement and marginal overlap with the same count projections."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from empirical import KEY, REGULAR, TERMINAL
from empirical_scores import HERE, gene_scores
from scores import paired
from stratified import contrast

METHODS = ['global', 'contact', 'sequence', 'shuffle']
CONTROLS = ['none', 'constant', 'intercept']


def check_match(first, second, bases):
    features = [*KEY, 'fold_a', 'fold_b', 'terminal', 'dist_bl', 'support',
                'OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS']
    for base in bases:
        features.extend([base, base + ':constant', base + ':intercept'])
    pd.testing.assert_frame_equal(first[features], second[features], rtol=1.e-10, atol=1.e-13)


def collect(fits, marginal, joint, genes):
    for gene in genes:
        log = (fits / gene / 'coupled_joint.log').read_text()
        line, = [s for s in log.splitlines() if s.startswith('Supported cells, mean mismatch TV/joint')]
        _, total, overlap, exact, maximum = line.rsplit(maxsplit=4)
        yield 'mismatch', dict(gene=gene, cells=int(total), marginal=float(overlap), joint=float(exact),
                               maximum=float(maximum))
        for root, context in [(marginal, 'overlap'), (joint, 'joint')]:
            slopes = pd.read_table(root / gene / 'coefficients.tsv')
            # The original fitted tables predate the context column.
            found = set(slopes.context) if 'context' in slopes else {'overlap'}
            if found != {context} or set(slopes.gene) != {gene}:
                raise ValueError(f'Unexpected fit for {gene} {context}.')
            for row in gene_scores(root / gene):
                yield 'genes', dict(context=context, **row)
        for table, bases in [('regular', REGULAR), ('strict', TERMINAL)]:
            first, second = [pd.read_table(root / gene / (table + '.tsv.gz')) for root in [marginal, joint]]
            check_match(first, second, bases)
            for subset in (['all', 'terminal'] if table == 'regular' else ['strict']):
                a, b = (t[t.terminal] if subset == 'terminal' else t for t in [first, second])
                for base in bases:
                    for method in METHODS:
                        x, y = [contrast(t, base, method) for t in [a, b]]
                        for key in ['folds', 'pairs', 'all_pairs', 'matches', 'all_matches']:
                            np.testing.assert_allclose(x[key], y[key], rtol=1.e-10, atol=1.e-13)
                        yield 'within', dict(dataset=gene, subset=subset, baseline=base, model=method,
                                             pairs=x['pairs'], overlap=x['log_ratio'], joint=y['log_ratio'])


def compare(scores, within):
    keys = ['dataset', 'subset', 'baseline', 'model']
    observed = scores.set_index([*keys, 'context'])
    if not observed.index.is_unique:
        raise ValueError('Duplicate gene and context.')
    for name in CONTROLS:
        a, b = [scores[(scores.context == ctx) & (scores.model == name)].set_index(keys).sort_index()
                for ctx in ['joint', 'overlap']]
        pd.testing.assert_frame_equal(a.drop(columns='context'), b.drop(columns='context'), rtol=1.e-10, atol=1.e-13)
    scored = scores.loc[scores.model.isin(METHODS)].merge(within[keys + ['joint', 'overlap']],
                                                         on=keys, how='left', validate='many_to_one')
    scored['model'] = scored.context + '_' + scored.model
    contrasts = [('joint_' + m, 'overlap_' + m) for m in METHODS]
    for measure in ['pooled', 'within']:
        if measure == 'within':
            scored['abs_log_ratio'] = np.abs(np.where(scored.context == 'joint', scored.joint, scored.overlap))
        for row in paired(scored, contrasts=contrasts, baselines=[*REGULAR, *TERMINAL]):
            if measure == 'pooled' or row['metric'] == 'abs_log_ratio':
                yield dict(analysis=measure, **row)


def run(args):
    registry = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv')
    genes = sorted(registry.loc[registry.status == 'included', 'gene'])
    results = {'mismatch': [], 'genes': [], 'within': []}
    for key, row in collect(args.fits, args.marginal, args.joint, genes):
        results[key].append(row)
    frames = {k: pd.DataFrame(rows) for k, rows in results.items()}
    frames['comparisons'] = pd.DataFrame(compare(frames['genes'], frames['within']))
    args.out.mkdir()
    for key, frame in frames.items():
        if key == 'genes':
            frame = frame[frame.context == 'joint']
        frame.to_csv(args.out / (key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(key, len(frame), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['fits', 'marginal', 'joint', 'out']:
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
