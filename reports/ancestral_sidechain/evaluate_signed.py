"""Cross-validate signed local effects at 8 Å and evaluate orientation diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from signed import BASES, GRID, REPORTS, SIGNED, TERMS
from evaluate_transfer import MEASURES, choices, extract, frequencies, reductions

METHODS = ['global', 'positive', *TERMS]
COMPARISONS = [('centered', 'centered_swap'), ('centered', 'global'), ('centered', 'raw'),
               ('raw', 'swap'), ('raw', 'global'), ('raw', 'positive'), ('positive', 'global'),
               ('background', 'global'), ('background', 'background_swap'), ('background', 'raw')]


def parameters(method):
    if method == 'global':
        return 'raw', [0.]
    if method == 'positive':
        return 'raw', list(GRID)
    return method, list(SIGNED)


def values(frame, method, genes, key):
    name, grid = parameters(method)
    matrix = frame[frame.term == name].pivot(index='dataset', columns='gamma', values=key)
    return matrix.loc[genes, grid].to_numpy()


def evaluate(frame, genes, weights, controls=None):
    settings, selected, contrasts = [], [], []
    for base in BASES:
        group = frame[frame.baseline == base]
        training = group[group.subset == 'all']
        pick, final = {}, {}
        for method in METHODS:
            x = values(training, method, genes, 'allocation_gain')
            pick[method] = choices(x, weights)
            grid = np.array(parameters(method)[1])
            final[method] = grid[choices(x, weights[:1], leave_out=False)[0, 0]]
            chosen = grid[pick[method][0]]
            settings.append(dict(baseline=base, method=method, eligible=np.isfinite(x).all(axis=1).sum(),
                                 negative=(chosen < 0.).sum(), zero=(chosen == 0.).sum(),
                                 positive=(chosen > 0.).sum(), full=final[method]))
        for subset in ['all', 'terminal']:
            panel = group[group.subset == subset]
            scores = {}
            for method in METHODS:
                name, grid = parameters(method)
                index = pick[method]
                subset_rows = panel[panel.term == name].set_index(['dataset', 'gamma'])
                for gene, idx in zip(genes, index[0], strict=True):
                    row = subset_rows.loc[(gene, grid[idx])]
                    selected.append(dict(dataset=gene, method=method, gamma=grid[idx], source='transfer',
                                         **row.to_dict()))
                if controls is not None:
                    development = controls[(controls.baseline == base) & (controls.subset == subset) &
                                           (controls.term == name) & (controls.gamma == final[method])]
                    for record in development.to_dict('records'):
                        selected.append(dict(method=method, source='development', **record))
                for metric in MEASURES:
                    scores[method, metric] = extract(values(panel, method, genes, metric), index)
            for a, b in COMPARISONS:
                for metric in MEASURES:
                    delta = scores[a, metric] - scores[b, metric]
                    if metric == 'abs_log_ratio':
                        delta = -delta
                    contrasts.append(dict(baseline=base, subset=subset, candidate=a, control=b,
                                          metric=metric, **reductions(delta, weights)))
    return {'settings': pd.DataFrame(settings), 'selected': pd.DataFrame(selected),
            'contrasts': pd.DataFrame(contrasts)}


def read(root, genes):
    curves, diagnostics = [], []
    for name in genes:
        frame = pd.read_table(root / (name + '.tsv'))
        slopes = pd.read_table(root / (name + '.slopes.tsv'))
        if (set(frame.dataset) != {name} or len(frame) != 2 * len(BASES) * len(SIGNED) * len(TERMS) or
                frame.duplicated(['subset', 'baseline', 'term', 'gamma']).any() or
                len(slopes) != len(TERMS) // 2 * len(BASES) or set(slopes.dataset) != {name}):
            raise ValueError(f'Unexpected panel data for {name}')
        for _, group in frame[frame.subset == 'all'].groupby('baseline'):
            np.testing.assert_allclose(group.expected_n, group.expected_n.iloc[0], rtol=1.e-11)
            np.testing.assert_allclose(group[group.gamma == 0].count_gain, 0., atol=1.e-12)
        curves.append(frame)
        diagnostics.append(slopes)
    return pd.concat(curves, ignore_index=True), pd.concat(diagnostics, ignore_index=True)


def summarize(root, out, controls=None):
    table = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    genes = sorted(table[table.status == 'included'].gene)
    weights = frequencies(len(genes), np.random.default_rng(62615), 5000)
    data, slopes = read(root, genes)
    cases, extra = read(controls, ['PEPC', 'PGK']) if controls else (None, None)
    results = evaluate(data, genes, weights, cases)
    results['derivatives'] = pd.concat([slopes, extra], ignore_index=True) if extra is not None else slopes
    out.mkdir()
    for name, frame in results.items():
        frame.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
    print(results['settings'].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out, args.controls)
