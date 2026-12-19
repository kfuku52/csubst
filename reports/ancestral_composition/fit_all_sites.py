"""Learn sequence-only and added packing effects with all observed positions eligible."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from all_sites import BASES, COLUMNS, NAMES, registry
from adaptive import DIRECTIONS
from learn import LIMIT, Sample, optimize
from traits import LIMIT as WIDE

OBJECTIVES = ['site', 'pair']


def limits(method, model):
    if method not in OBJECTIVES or model not in DIRECTIONS:
        raise ValueError('Unknown likelihood or feature set.')
    return np.array([WIDE if k == 'V' or method == 'pair' else LIMIT for k in model])


def sample(directory, genes, method, baseline):
    fitted = []
    for gene in genes:
        with np.load(directory / (gene + '.npz'), allow_pickle=False) as record:
            if str(record['gene']) != gene or record['columns'].tolist() != COLUMNS:
                raise ValueError('Incorrect input file.')
            prefix = 'direct_' + baseline + '_' if method == 'pair' else ''
            item = {k: record[prefix + k] for k in ['x', 'y', baseline]}
            item['x'] = item['x'][:, :, :len(NAMES)]
            for k in ['y', baseline]:
                np.testing.assert_allclose(item[k].sum(axis=1), record[k].sum(axis=1), rtol=1.e-12, atol=1.e-14)
            fitted.append(item)
    return Sample.pool(fitted, baseline, width=len(NAMES))


def coefficients(example, genes, method, baseline):
    for name in DIRECTIONS:
        use = [NAMES.index(term) for term in name]
        bounds = limits(method, name)
        for i in range(-1, len(genes)):
            loss = example.objective(use, i) if example is not None else None
            beta, value, residual = optimize(loss, len(use), limit=bounds)
            x = np.zeros(len(NAMES))
            x[use] = beta
            yield dict(baseline=baseline, method=method, model=name, heldout=genes[i] if i >= 0 else 'none',
                       training_gain=value, residual=residual, **dict(zip(NAMES, x, strict=True)))


def load_weights(path, omit=None, *, sequence_only=False):
    frame = pd.read_table(path, converters={k: float for k in NAMES})
    held = 'none' if omit is None else omit
    frame = frame[frame.heldout == held]
    if frame.empty:
        raise ValueError(f'No all-site fit excluding {omit}.')
    result = {}
    for base in BASES:
        weights = {}
        for method in OBJECTIVES:
            rows = frame[(frame.baseline == base) & (frame.method == method)]
            if sorted(rows.model) != sorted(DIRECTIONS):
                raise ValueError('Incomplete coefficient set.')
            for row in rows.itertuples():
                name = row.model
                if sequence_only and name != 'VA':
                    continue
                beta = np.array([getattr(row, k) for k in NAMES])
                use = [NAMES.index(k) for k in name]
                if (not np.isfinite(beta).all() or np.any(np.delete(beta, use))
                        or (np.abs(beta[use]) > limits(method, name) + 1.e-13).any()):
                    raise ValueError('Invalid coefficient.')
                weights[method + '_' + name] = beta
        result[base] = weights
    return result


def learn(training, out):
    genes, _ = registry('enzymes')
    fits = []
    for method in OBJECTIVES:
        for base in BASES:
            inputs = sample(training, genes, method, base)
            group = list(coefficients(inputs, genes, method, base))
            fits.extend(group)
            print(method, base, len(group), 'fits, maximum residual', max(row['residual'] for row in group),
                  flush=True)
    pd.DataFrame(fits).to_csv(out, sep='\t', index=False, float_format='%.17g', mode='x')
    for gene in [None, *genes]:
        load_weights(out, gene)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    learn(args.training, args.out)
