"""Apply the frozen direct pair predictions to one selected group of pairs."""
from pathlib import Path

import numpy as np
import pandas as pd

from traits import BASES, NAMES, expected, normalize
from evaluate_traits import coefficients
from adaptive import DIRECTIONS

SOURCE = Path(__file__).resolve().with_name('weights.tsv')


def frozen_pairs(omit=None):
    table = pd.read_table(SOURCE, converters={k: float for k in NAMES})
    genes = sorted(set(table.heldout) - {'none'})
    if omit is not None and omit not in genes:
        raise ValueError('Unknown training gene. Choose from ' + ', '.join(genes))
    panel = 'enzymes' if omit is not None else 'replication'
    weights = {}
    for base in BASES:
        settings = dict(coefficients(table, panel, omit, base))
        weights[base] = {name: settings[name] for name in DIRECTIONS}
    return weights


def apply_pairs(base, active, ranks, weights):
    if (base.ndim != 2 or base.shape != active.shape or active.dtype != bool
            or ranks.ndim != 2 or ranks.shape[0] != base.shape[1] or ranks.shape[1] < len(NAMES)):
        raise ValueError('Incompatible trait shapes.')
    x = ranks[:, :len(NAMES)]
    if (not np.isfinite(base).all() or np.any(base < 0.) or not np.isfinite(x).all() or np.any(np.abs(x) > .5)):
        raise ValueError('Invalid expected match count or trait rank.')
    features = expected(base, active, x)
    initial = base.sum(axis=1)
    group = np.zeros(len(initial), dtype=int)
    result = {}
    for name in DIRECTIONS:
        eta = features @ weights[name]
        result[name] = normalize(initial, initial * np.exp(eta), group)
    return features, result
