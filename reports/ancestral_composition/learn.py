"""Fit global coefficients from conditional likelihoods on previously held-out clades."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from compose import BASES, COLUMNS, MODELS, registry

LIMIT = np.log(4.)
PENALTY = 1.e-4


def indices(model):
    terms = list(model.removesuffix('Zs')) + (['Zs'] if model.endswith('Zs') else [])
    return [COLUMNS.index(name) for name in terms]


@dataclass
class Sample:
    features: np.ndarray
    probability: np.ndarray
    fold: np.ndarray
    owners: np.ndarray
    mass: np.ndarray
    moments: np.ndarray

    @classmethod
    def pool(cls, blocks, label, width=len(COLUMNS)):
        features, probabilities, group, owners, totals, moments = [], [], [], [], [], []
        eligible = 0
        for i, row in enumerate(blocks):
            x, base, y = row['x'], row[label], row['y']
            if x.shape != (*base.shape, width) or y.shape != base.shape:
                raise ValueError('Inconsistent training dimensions.')
            if not all(np.isfinite(v).all() for v in [x, base, y]) or (base < 0.).any() or (y < 0.).any():
                raise ValueError('Invalid training features or exposure.')
            if ((base == 0.) & (y > 0.)).any():
                raise ValueError('The model does not support an observed cell.')
            amount = y.sum()
            if not amount:
                moments.append(np.zeros(width))
                continue
            keep = y.sum(axis=1) > 0.
            x, base, y = x[keep], base[keep], y[keep] / amount
            prob = base / base.sum(axis=1, keepdims=True)
            rows, cols = np.nonzero(prob)
            features.append(x[rows, cols])
            probabilities.append(prob[rows, cols])
            group.append(eligible + rows)
            owners.extend([i] * len(y))
            totals.extend(y.sum(axis=1))
            moments.append(np.einsum('pi,pik->k', y, x))
            eligible += len(y)
        if not features:
            return None
        return cls(np.concatenate(features), np.concatenate(probabilities), np.concatenate(group),
                   np.array(owners), np.array(totals), np.stack(moments))

    def objective(self, columns, omit=-1, penalty=PENALTY):
        # Fold masses sum to one within each gene. Held-out genes get
        # exactly zero weight, with the other genes equally weighted.
        mass = self.mass * (self.owners != omit)
        n = mass.sum()
        if not n:
            return None
        mass = mass / n
        x = np.ascontiguousarray(self.features[:, columns])
        observed = self.moments[:, columns]
        target = observed[np.arange(len(observed)) != omit].sum(axis=0) / n

        def loss(beta):
            weighted = self.probability * np.exp(x @ beta)
            normalizer = np.bincount(self.fold, weights=weighted)
            ridge = penalty * (beta @ beta) if np.ndim(penalty) == 0 else (penalty * beta) @ beta
            value = mass @ np.log(normalizer) - target @ beta + .5 * ridge
            fitted = x.T @ (weighted * (mass / normalizer)[self.fold])
            gradient = fitted - target + penalty * beta
            return value, gradient

        return loss


def optimize(loss, size, limit=LIMIT):
    zero = np.zeros(size)
    if loss is None:
        return zero, 0., 0.
    limits = np.broadcast_to(limit, size)
    result = minimize(loss, zero, jac=True, method='L-BFGS-B', bounds=[(-x, x) for x in limits],
                      options={'gtol': 1.e-10, 'ftol': 1.e-14, 'maxls': 50})
    beta = result.x
    score, gradient = loss(beta)
    residual = np.max(np.abs(beta - np.clip(beta - gradient, -limits, limits)))
    if not result.success or not np.isfinite(score) or score > 1.e-10 or not residual <= 1.e-7:
        raise ArithmeticError(f'Conditional fit failed with residual {residual}: {result.message}')
    return beta, -score, residual


def fit(blocks, genes, label):
    sample = Sample.pool(blocks, label)
    for name in MODELS:
        cols = indices(name)
        for omit in range(-1, len(genes)):
            loss = sample.objective(cols, omit) if sample is not None else None
            beta, score, residual = optimize(loss, len(cols))
            full = np.zeros(len(COLUMNS))
            full[cols] = beta
            yield dict(baseline=label, model=name, heldout=genes[omit] if omit >= 0 else 'none',
                       training_gain=score, residual=residual, **dict(zip(COLUMNS, full, strict=True)))
        print(label, name, 'coefficient vectors complete', flush=True)


def training(root):
    genes, _ = registry('enzymes')
    blocks = []
    for gene in genes:
        with np.load(root / (gene + '.npz'), allow_pickle=False) as row:
            if str(row['gene']) != gene or row['columns'].tolist() != COLUMNS:
                raise ValueError(f'Unexpected study input for {gene}')
            blocks.append({k: row[k] for k in [*BASES, 'y', 'x']})
    return blocks, genes


def learn(root, output):
    blocks, genes = training(root)
    results = pd.DataFrame([record for base in BASES for record in fit(blocks, genes, base)])
    results.to_csv(output, sep='\t', index=False, float_format='%.17g', mode='x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    learn(args.root, args.out)
