"""Transfer a width and slope together using out-of-protein allocation scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smooth import BASES, GRID, KERNELS, REPORTS
from evaluate_transfer import MEASURES, choices, extract, frequencies, reductions

METHODS = ['global', 'hard', 'gauss', 'swap']
PAIRS = [('gauss', 'swap'), ('gauss', 'global'), ('gauss', 'hard'), ('hard', 'global'), ('swap', 'global')]


def params(model):
    if model == 'global':
        return [(0., 'hard_8')]
    names = [k for k in KERNELS if k.startswith(model + '_')]
    return [(gamma, name) for gamma in GRID for name in names]


def matrix(rows, genes, method, metric):
    """Order proposals by slope first, width second. The first maximum wins ties."""
    lookup = rows.pivot(index='dataset', columns=['gamma', 'term'], values=metric)
    return lookup.loc[genes, params(method)].to_numpy()


def read(work, genes):
    frames = []
    for gene in genes:
        frame = pd.read_table(work / (gene + '.tsv'))
        if set(frame.dataset) != {gene} or len(frame) != len(BASES) * 2 * len(KERNELS) * len(GRID):
            raise ValueError(f'Missing candidates for {gene}')
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def evaluate(data, genes, weights, development=None):
    selected, contrasts, diagnostics = [], [], []
    for base in BASES:
        train = data[(data.baseline == base) & (data.subset == 'all')]
        fits, controls = {}, {}
        for method in METHODS:
            values = matrix(train, genes, method, 'allocation_gain')
            fits[method] = choices(values, weights)
            pooled = choices(values, weights[:1], leave_out=False)[0, 0]
            controls[method] = np.full(2, pooled, dtype=int)
            gamma, kernel = params(method)[pooled]
            diagnostics.append(dict(baseline=base, method=method, eligible=np.isfinite(values).all(axis=1).sum(),
                                    gamma=gamma, kernel=kernel))
        for subset in ['all', 'terminal']:
            group = data[(data.baseline == base) & (data.subset == subset)]
            dev = None if development is None else development[(development.baseline == base) &
                                                               (development.subset == subset)]
            scores = {}
            for method in METHODS:
                index = fits[method]
                for source, rows, names, chosen in [('transfer', group, genes, index[0]),
                                                    ('development', dev, ['PEPC', 'PGK'], controls[method])]:
                    if rows is None:
                        continue
                    lookup = rows.set_index(['dataset', 'gamma', 'term'])
                    for gene, k in zip(names, chosen, strict=True):
                        gamma, kernel = params(method)[k]
                        row = lookup.loc[(gene, gamma, kernel)]
                        selected.append(dict(dataset=gene, source=source, method=method, gamma=gamma,
                                             kernel=kernel, **row.to_dict()))
                for metric in MEASURES:
                    scores[method, metric] = extract(matrix(group, genes, method, metric), index)
            for a, b in PAIRS:
                for metric in MEASURES:
                    delta = scores[a, metric] - scores[b, metric]
                    if metric == 'abs_log_ratio':
                        delta = -delta
                    contrasts.append(dict(subset=subset, baseline=base, candidate=a, control=b,
                                          metric=metric, **reductions(delta, weights)))
    return {'selected': pd.DataFrame(selected), 'contrasts': pd.DataFrame(contrasts),
            'transfer': pd.DataFrame(diagnostics)}


def summarize(work, out, controls):
    frame = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    genes = sorted(frame[frame.status == 'included'].gene)
    weights = frequencies(len(genes), np.random.default_rng(62615), 5000)
    cases = read(controls, ['PEPC', 'PGK']) if controls else None
    tables = evaluate(read(work, genes), genes, weights, cases)
    out.mkdir()
    for name, table in tables.items():
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
    stats = tables['contrasts']
    print(stats[(stats.subset == 'all') & (stats.control == 'swap')].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', type=Path)
    args = parser.parse_args()
    summarize(args.work, args.out, args.controls)
