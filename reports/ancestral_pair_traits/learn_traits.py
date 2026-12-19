"""Fit log-linear models for matching pair totals, conditionally on each held-out set."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from traits import BASES, LIMIT, MODELS, NAMES, inputs
from learn import Sample, optimize


def block(record, label):
    group = record['group']
    sizes = np.bincount(group)
    if not len(sizes) or not sizes.min() or np.any(group < 0):
        raise ValueError('Invalid group assignments.')
    shape = (len(sizes), int(sizes.max()))

    def pack(values):
        # Padded cells have zero weight. Every pair belongs to one fold.
        result = np.zeros(shape + values.shape[1:])
        for row, count in enumerate(sizes):
            result[row, :count] = values[group == row]
        return result

    return dict(x=pack(record[label + '_x']), y=pack(record['OCNany2spe']), **{label: pack(record[label])})


def key(model):
    return [NAMES.index(c) for c in model]


def estimates(records, label):
    names = list(records)
    sample = Sample.pool([block(r, label) for r in records.values()], label, width=len(NAMES))
    for model in MODELS:
        active = key(model)
        for skip in range(-1, len(names)):
            objective = sample.objective(active, skip) if sample is not None else None
            beta, gain, residual = optimize(objective, len(active), limit=LIMIT)
            coefs = np.zeros(len(NAMES))
            coefs[active] = beta
            yield dict(baseline=label, model=model, heldout=names[skip] if skip >= 0 else 'none',
                       training_gain=gain, residual=residual, **dict(zip(NAMES, coefs, strict=True)))
        print(label, model, 'weights complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = inputs('enzymes', args.input)
    fit = pd.DataFrame([row for label in BASES for row in estimates(data, label)])
    fit.to_csv(args.output, sep='\t', index=False, float_format='%.17g', mode='x')
