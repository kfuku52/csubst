"""Compare transferred pair coefficients with the original profile and frozen site totals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from traits import BASES, LIMIT, MODELS, NAMES, PANELS, inputs, normalize
from learn_traits import key
from evaluate_composition import contrast, validate
from scores import score

TESTS = [(name, 'none') for name in MODELS] + [('VAP', 'VA'), ('VAP', 'VAS'), ('VAP', 'fixed'),
                                                ('VA', 'V'), ('VA', 'fixed')]
METRICS = ['count_gain', 'odds_gain', 'abs_log_ratio', 'profile_rms']


def coefficients(table, panel, gene, label):
    skip = 'none' if panel == 'replication' else gene
    values = table[(table.baseline == label) & (table.heldout == skip)]
    if sorted(values.model) != sorted(MODELS):
        raise ValueError('Expected one complete fit per direction.')
    for row in values.itertuples():
        beta = np.array([getattr(row, k) for k in NAMES])
        if (not np.isfinite(beta).all() or (np.abs(beta) > LIMIT + 1.e-13).any()
                or np.any(np.delete(beta, key(row.model)))):
            raise ValueError('Invalid coefficient vector.')
        yield row.model, beta


def predict(record, table):
    panel, gene = str(record['panel']), str(record['gene'])
    cols = ['dist_bl', 'OCNany2spe', 'OCSany2spe', 'codon_ECS', 'ECSany2spe', *BASES]
    frame = pd.DataFrame({k: record[k] for k in cols})
    band = np.searchsorted(frame.dist_bl.quantile([.25, .5, .75]).to_numpy(), frame.dist_bl)
    for label in BASES:
        original = record[label]
        x, group = record[label + '_x'], record['group']
        yield dict(dataset=gene, panel=panel, **score(frame, band, label, 'none'), joint_gain=0.)
        for name, beta in [('fixed', None), *coefficients(table, panel, gene, label)]:
            col = label + ':' + name
            if beta is None:
                frame[col] = record[label + '_fixed']
            else:
                frame[col] = normalize(original, original * np.exp(x @ beta), group)
            # Compare totals only. Within-pair allocations stay at their
            # reference values even in the control using the old totals.
            frame[col + ':allocation'] = 0.
            row = score(frame, band, label, name)
            yield dict(dataset=gene, panel=panel, **row, joint_gain=row['count_gain'])


def check(frame, reference):
    fields = ['pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s', 'q1', 'q2', 'q3', 'q4',
              'count_gain', 'odds_gain', 'profile_rms']
    for method, old in [('none', 'none'), ('fixed', 'VAP')]:
        keys = ['dataset', 'baseline']
        a = frame[frame.model == method].set_index(keys).sort_index()
        b = reference[reference.model == old].set_index(keys).sort_index()
        pd.testing.assert_frame_equal(a[fields].astype(float), b[fields].astype(float),
                                      check_exact=False, rtol=1.e-9, atol=1.e-12)


def compare(frame, genes):
    result = pd.DataFrame(contrast(frame, genes, TESTS))
    return result[result.metric.isin(METRICS)]


def evaluate(args):
    records = inputs(args.panel, args.folder)
    genes = sorted(records)
    table = pd.read_table(args.weights, converters={name: float for name in NAMES})
    raw = pd.DataFrame([r for record in records.values() for r in predict(record, table)])
    frame = validate(raw, args.panel, genes, methods=['none', 'fixed', *MODELS])
    check(frame, pd.read_table(args.reference))
    summary = dict(genes=frame.drop(columns=['allocation_gain', 'joint_gain']), contrasts=compare(frame, genes))
    if args.quality:
        quality = pd.read_table(args.quality)
        if sorted(quality.gene) != genes:
            raise ValueError('Unexpected quality table.')
        keep = sorted(quality.loc[quality[['nonfinite', 'warning_lines']].eq(0).all(axis=1), 'gene'])
        if keep and len(keep) < len(genes):
            summary['sensitivity'] = compare(frame[frame.dataset.isin(keep)], keep)
    args.out.mkdir()
    for name, data in summary.items():
        data.to_csv(args.out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(data), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    for field in ['folder', 'weights', 'reference', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--quality', type=Path)
    evaluate(parser.parse_args())
