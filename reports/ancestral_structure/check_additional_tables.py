"""Recompute the class and reserved-protein effects from explicit bootstrap draws."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_trend_tables import CHECK, direct, numeric
from evaluate_classes import BASES, COHORTS, LOSS, METRICS, MODELS, TESTS as CLASS_TESTS, reference
from evaluate_confirmation import PANEL, PLACES, SITE_TESTS, TERMS, TESTS, read_inputs, validate
from fit_varying import HERE

KEY = ['model', 'control', 'metric']
TOTALS = ['observed_n', 'observed_s', 'expected_n', 'expected_s']


def check_block(table, effects, selected, tests, metrics):
    records = effects.set_index(KEY)
    expected = {(m, c, k) for m, c in tests for k in metrics}
    if not records.index.is_unique or set(records.index) != expected:
        raise ValueError('Missing or repeated comparisons.')
    n = len(selected)
    sample = np.random.default_rng(91183).integers(n, size=(10000, n)) if n else None
    values = {k: v.set_index('dataset').loc[selected] for k, v in table.groupby('model')}
    for (model, control, field), row in records.iterrows():
        # direct() takes control minus candidate. Negate scores where larger is better.
        direction = 1. if field in LOSS else -1.
        a, b = [direction * values[k][field].to_numpy() for k in [control, model]]
        row = row.copy()
        row[['before', 'after']] *= direction
        direct(a, b, sample, row)
    return len(records)


def eligible(bands, base):
    raw = bands[bands.baseline == base]
    totals = raw[TOTALS].to_numpy()
    if not np.isfinite(totals).all() or (totals < 0.).any():
        raise ValueError('Invalid raw support.')
    good = raw[TOTALS].ge(1.).all(axis=1).groupby(raw.dataset).all()
    return sorted(good.index[good])


def classes(root):
    data = pd.read_table(root / 'class_genes.tsv', converters={key: numeric for key in METRICS})
    effects = pd.read_table(root / 'class_effects.tsv', converters={key: numeric for key in CHECK})
    if set(data.panel) != set(COHORTS):
        raise ValueError('Unexpected set of class panels.')
    n = 0
    for panel in COHORTS:
        previous, bands = reference(panel)
        genes = sorted(previous.dataset.unique())
        frame = data[data.panel == panel]
        idx = frame.set_index(['dataset', 'model', 'baseline']).index
        expected = pd.MultiIndex.from_product([genes, MODELS, BASES])
        if not idx.is_unique or set(idx) != set(expected):
            raise ValueError('Invalid class design.')
        for label in BASES:
            group = frame[frame.baseline == label]
            rows = effects[(effects.panel == panel) & (effects.baseline == label)]
            for floor, selected in enumerate([genes, eligible(bands, label)]):
                n += check_block(group, rows[rows.floor == floor], selected, CLASS_TESTS, METRICS)
    if n != len(effects):
        raise ValueError('Unaccounted class comparisons.')
    print(n, 'class effects verified from', len(data), 'gene profiles.')


def confirmation(root):
    data, bands, positions, quality = read_inputs(root)
    effects = pd.read_table(root / 'effects.tsv', converters={key: numeric for key in CHECK})
    genes = sorted(quality.gene)
    validate(data, bands, positions, genes)
    clean = sorted(quality.query('nonfinite == 0 and warning_lines == 0').gene)
    n = 0
    for label in BASES:
        group = data[data.baseline == label]
        pos = positions[positions.baseline == label]
        models = []
        for name in TERMS:
            t = pos.pivot(index='dataset', columns='band', values=name)
            models.append(t.assign(model=name, near_minus_far=t.q1 - t.q4).reset_index())
        site = pd.concat(models)
        subsets = {'all': genes, 'floor1': eligible(bands, label)}
        if len(clean) < len(genes):
            subsets['clean'] = clean
        for subset, selected in subsets.items():
            rows = effects[(effects.panel == PANEL) & (effects.baseline == label) & (effects.subset == subset)]
            n += check_block(group, rows[rows.outcome == 'pair'], selected, TESTS, METRICS)
            n += check_block(site, rows[rows.outcome == 'conditional'], selected, SITE_TESTS, PLACES)
    if n != len(effects):
        raise ValueError('Unaccounted confirmation comparisons.')
    print(n, 'confirmation effects verified from', len(data), 'gene profiles and', len(positions), 'site summaries.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--classes', type=Path)
    cli.add_argument('--confirmation', type=Path)
    args = cli.parse_args()
    if args.classes or not args.confirmation:
        classes(args.classes or HERE)
    if args.confirmation or not args.classes:
        confirmation(args.confirmation or HERE / PANEL)
