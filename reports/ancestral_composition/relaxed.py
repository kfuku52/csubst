"""Sensitivity of packing to wider and piecewise linear effects of site variability."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compose import BASES, COLUMNS, Fold
from learn import LIMIT, PENALTY, Sample, optimize, training

PIECES = [f'V{k+1}' for k in range(4)]
NAMES = COLUMNS + PIECES
MAX_RATE = np.log(100.)
EXPANDED = {f'{kind}_{m}': (['V'] if kind == 'wide' else PIECES) + list(m[1:])
            for kind in ['wide', 'spline'] for m in ['VA', 'VAP', 'VAS']}


def segments(x):
    v = x[..., :1]
    knots = np.arange(-2, 2) * .25
    ramps = np.clip(v - knots, 0., .25) - np.clip(-knots, 0., .25)
    np.testing.assert_allclose(ramps.sum(axis=-1), v[..., 0], atol=1.e-13)
    return np.concatenate([x, ramps], axis=-1)


def expanded(folds):
    return [Fold(f.ids, segments(f.x), f.active) for f in folds]


def settings(terms):
    cols = [NAMES.index(t) for t in terms]
    bounds = np.array([MAX_RATE if t.startswith('V') else LIMIT for t in terms])
    penalties = np.array([.25 if t in PIECES else 1. for t in terms]) * PENALTY
    return cols, bounds, penalties


def fit(blocks, genes, label):
    sample = Sample.pool(blocks, label, width=len(NAMES))
    for model, terms in EXPANDED.items():
        cols, bounds, penalties = settings(terms)
        for omit in range(-1, len(genes)):
            loss = sample.objective(cols, omit, penalties) if sample is not None else None
            beta, score, residual = optimize(loss, len(cols), limit=bounds)
            full = np.zeros(len(NAMES))
            full[cols] = beta
            yield dict(baseline=label, model=model, heldout=genes[omit] if omit >= 0 else 'none',
                       training_gain=score, residual=residual, **dict(zip(NAMES, full, strict=True)))
        print(label, model, 'coefficient vectors complete', flush=True)


def learn(root, target):
    blocks, genes = training(root)
    for block in blocks:
        block['x'] = segments(block['x'])
    rows = pd.DataFrame([row for label in BASES for row in fit(blocks, genes, label)])
    rows.to_csv(target, sep='\t', float_format='%.17g', index=False, mode='x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    learn(args.input, args.output)
