"""Test scaled exchange weights on proteins distinct from those used for all coefficients."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exchange import METRICS, NUMBERS, compare, empirical_scores, inputs, subsets
from exchanges import design, predict
from scale_exchange import BASES, CASES, HERE, LIMITS, NAMES, load_weights, sample

TESTS = []
for case in CASES:
    for limit in LIMITS:
        start = f'{case}_{int(limit)}_G'
        TESTS.extend([(start + 'C', start + suffix) for suffix in ['', 'L', 'R']])
        TESTS.extend([(start + 'C', 'raw'), (start, 'raw')])


def estimates(data, label, group, weights):
    b, x = design(data, label)
    coefficients = {'raw': np.zeros(len(NAMES)), **weights}
    output, error = predict(data['pairs'], group, b, x, coefficients)
    for values in output.values():
        np.testing.assert_allclose(values.sum(), b.sum(), rtol=1.e-12, atol=0.)
    return b, x, output, coefficients, error


def verify(frame, panel, genes):
    keys = ['baseline', 'dataset', 'model']
    models = {name for pair in TESTS for name in pair}
    wanted = pd.MultiIndex.from_product([BASES, genes, models])
    if frame.duplicated(keys).any() or set(frame.set_index(keys).index) != set(wanted):
        raise ValueError('Incomplete scaled profiles.')
    previous = pd.read_table(HERE / 'exchange_genes.tsv')
    old = previous[previous.panel == panel]
    for new, source in [('raw', 'raw'), ('scaled_1_G', 'unit_G')]:
        a = frame[frame.model == new].set_index(keys[:2]).sort_index()
        b = old[old.model == source].set_index(keys[:2]).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        columns = ['exchanges', 'mass', 'exchange_gain', *NUMBERS]
        np.testing.assert_allclose(a[columns], b[columns], rtol=1.e-9, atol=1.e-11, equal_nan=True)


def run(root, path, out):
    weights = load_weights(path)
    panels, tests = [], []
    for panel in ['replication', 'validation']:
        genes, _ = sample(panel)
        rows = []
        for gene in genes:
            data = inputs(root, panel, gene)
            rows.extend(empirical_scores(data, panel, gene, weights, estimates))
            print(panel, gene, 'predictions complete.', flush=True)
        table = pd.DataFrame(rows)
        verify(table, panel, genes)
        panels.append(table)
        for label in BASES:
            frame = table[table.baseline == label]
            for subset, chosen in subsets(panel, label, genes):
                records = compare(frame, chosen, TESTS, [*METRICS, 'exchange_gain'])
                tests.extend(dict(panel=panel, baseline=label, subset=subset, **row) for row in records)
    out.mkdir()
    for name, table in [('scale_genes', pd.concat(panels)), ('scale_effects', pd.DataFrame(tests))]:
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['root', 'weights', 'out']:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.root, args.weights, args.out)
