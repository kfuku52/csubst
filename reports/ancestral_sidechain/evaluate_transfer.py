"""Leave one protein out of calibration, refitting the coefficient in each bootstrap draw."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from geometry import REPORTS
from transfer import BASES, GRID, TERMS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from panel_score import bounds, frequencies

MEASURES = ('count_gain', 'allocation_gain', 'odds_gain', 'abs_log_ratio')
PAIRS = ([(key, 'global') for key in TERMS] +
         [('side', key) for key in ('matched', 'alpha', 'linear', 'random')] +
         [('matched_side', key) for key in ('side', 'alpha')])


def choices(training, weights, leave_out=True):
    """Maximize allocation gain, explicitly excluding every replicate of the test protein."""
    valid = np.isfinite(training).all(axis=1)
    selected = np.zeros((len(weights), len(training) if leave_out else 1), dtype=int)
    for i in range(selected.shape[1]):
        keep = valid.copy()
        if leave_out:
            keep[i] = False
        # The denominator is constant over gamma. Argmax picks the first (smallest)
        # coefficient for ties, including an empty training set.
        selected[:, i] = np.argmax(weights[:, keep] @ training[keep], axis=1)
    return selected


def matrix(frame, genes, key):
    values = frame.pivot(index='dataset', columns='gamma', values=key)
    if not set(values.index) == set(genes) or not set(values.columns) == set(GRID):
        raise ValueError('The full coefficient grid is required in every protein.')
    return values.loc[genes, list(GRID)].to_numpy()


def extract(values, picks):
    return values[np.arange(len(values))[None, :], picks]


def reductions(delta, weights):
    valid = np.isfinite(delta)
    n = (weights * valid).sum(axis=1)
    average = np.divide((weights * np.where(valid, delta, 0.)).sum(axis=1), n,
                        out=np.full(len(weights), np.nan), where=n > 0)
    lo, hi = bounds(average)
    first = delta[0, valid[0]]
    return dict(genes=len(first), undefined=delta.shape[1] - len(first), wins=(first > 1.e-12).sum(),
                ties=(np.abs(first) <= 1.e-12).sum(), mean=average[0], low=lo, high=hi,
                median=np.median(first) if len(first) else np.nan)


def evaluate(frame, genes, weights):
    selected, contrasts, curves = [], [], []
    for base in BASES:
        group = frame[frame.baseline == base]
        fit = {}
        for key in TERMS:
            train = group[(group.subset == 'all') & (group.term == key)]
            training = matrix(train, genes, 'allocation_gain')
            fit[key] = choices(training, weights)
            for gamma, part in train.groupby('gamma'):
                row = dict(baseline=base, term=key, gamma=gamma, valid=part.allocation_gain.notna().sum())
                curves.append({**row, **part[list(MEASURES)].mean().to_dict()})
        for subset in ('all', 'terminal'):
            panels = {name: part for name, part in group[group.subset == subset].groupby('term')}
            for evaluation in ('transfer', 'unit'):
                results = {}
                for key in TERMS:
                    data = panels[key]
                    indices = fit[key] if evaluation == 'transfer' else np.full_like(fit[key], GRID.index(1.))
                    picked = np.asarray(GRID)[indices[0]]
                    lookup = data.set_index(['dataset', 'gamma'])
                    for i, gene in enumerate(genes):
                        row = lookup.loc[(gene, picked[i]), :]
                        selected.append(dict(dataset=gene, evaluation=evaluation, gamma=picked[i],
                                             **row.drop(labels='source').to_dict()))
                    results[key] = {}
                    for metric in MEASURES:
                        values = matrix(data, genes, metric)
                        results[key][metric] = extract(values, indices)
                        if key == TERMS[0]:
                            results.setdefault('global', {})[metric] = values[:, 0][None, :]
                        else:
                            np.testing.assert_allclose(values[:, 0], results['global'][metric][0],
                                                       rtol=1.e-10, atol=1.e-13)
                for candidate, control in PAIRS:
                    for metric in MEASURES:
                        diff = results[candidate][metric] - results[control][metric]
                        if metric == 'abs_log_ratio':
                            diff = -diff
                        contrasts.append(dict(baseline=base, subset=subset, evaluation=evaluation,
                                              candidate=candidate, control=control, metric=metric,
                                              **reductions(diff, weights)))
    return pd.DataFrame(selected), pd.DataFrame(contrasts), pd.DataFrame(curves)


def development(frame, controls, genes):
    if set(frame.dataset) & set(controls.dataset):
        raise ValueError('The development proteins cannot belong to the training panel.')
    picked = []
    for base in BASES:
        for key in TERMS:
            part = frame[(frame.baseline == base) & (frame.term == key) & (frame.subset == 'all')]
            training = matrix(part, genes, 'allocation_gain')
            weights = np.ones((1, len(genes)))
            j = choices(training, weights, leave_out=False)[0, 0]
            subset = controls[(controls.baseline == base) & (controls.term == key) &
                              controls.gamma.isin([0., GRID[j]])].copy()
            subset['selected'] = subset.gamma == GRID[j]
            picked.append(subset)
    return pd.concat(picked, ignore_index=True).drop(columns='source')


def read(work, genes):
    expected = len(BASES) * len(TERMS) * len(GRID) * 2
    parts = []
    for gene in genes:
        data = pd.read_table(work / (gene + '.tsv'))
        if (len(data) != expected or set(data.dataset) != {gene} or
                data.duplicated(['baseline', 'term', 'gamma', 'subset']).any()):
            raise ValueError(f'Incomplete or repeated grid in {gene}.')
        for _, subset in data[data.subset == 'all'].groupby('baseline'):
            np.testing.assert_allclose(subset.expected_n, subset.expected_n.iloc[0], rtol=1.e-11, atol=1.e-13)
        parts.append(data)
    return pd.concat(parts, ignore_index=True)


def summarize(work, out, controls=None):
    panel = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    genes = sorted(panel[panel.status == 'included'].gene)
    data = read(work, genes)
    weights = frequencies(len(genes), np.random.default_rng(45287), 5000)
    results, differences, curves = evaluate(data, genes, weights)
    tables = dict(genes=results, contrasts=differences, training=curves)
    if controls:
        tables['development'] = development(data, read(controls, ['PEPC', 'PGK']), genes)
    out.mkdir()
    for name, frame in tables.items():
        frame.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
    print(differences[(differences.baseline == 'N_moment') & (differences.subset == 'all') &
                      (differences.evaluation == 'transfer') & (differences.candidate == 'matched_side') &
                      (differences.control == 'global')].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', type=Path)
    args = parser.parse_args()
    summarize(args.work, args.out, args.controls)
