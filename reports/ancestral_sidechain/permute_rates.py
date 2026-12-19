"""Reassign complete histories and test a geometry-only explanation of a negative effect."""
import argparse
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rate_oracle import FIRST, evaluate, kernels, orientation, predictions, sample_states, scaffold
from panel_score import bounds, frequencies

LAYOUTS = ['original', 'within_rate', 'free']
METRICS = ['slope', 'exact_mean_slope', 'gamma', 'allocation_gain', 'count_gain', 'reduction']


def groups(labels, mapped):
    return [np.flatnonzero(mapped & (labels == v)) for v in np.unique(labels[mapped])]


def reassign(size, blocks, rng):
    order = np.arange(size)
    for indices in blocks:
        order[indices] = rng.permutation(indices)
    return order


def expectation(residual, mismatch, weights, blocks):
    """Average the bilinear derivative under the product of block permutations."""
    r = np.array([residual[:, idx].sum(axis=1) for idx in blocks])
    d = np.array([mismatch[:, idx].sum(axis=1) for idx in blocks])
    value = 0.
    for i, a in enumerate(blocks):
        for j, b in enumerate(blocks):
            denominator = len(a) * (len(b) - (i == j))
            if denominator == 0:
                continue
            total = r[i] @ d[j]
            if i == j:
                total -= np.einsum('ij,ij->', residual[:, a], mismatch[:, a])
            value += weights[np.ix_(a, b)].sum() * total / denominator
    return value


def check():
    rng = np.random.default_rng(786)
    x, y = rng.normal(size=(2, 7, 6))
    weights = rng.normal(size=(6, 6))
    np.fill_diagonal(weights, 0.)
    for groups_ in [[range(6)], [[0, 3, 4], [1, 2], [5]]]:
        draws = []
        for configs in product(*(permutations(a) for a in groups_)):
            idx = np.arange(6)
            for pos, perm in zip(groups_, configs, strict=True):
                idx[pos] = perm
            draws.append(np.sum(x[:, idx] * (y[:, idx] @ weights.T)))
        np.testing.assert_allclose(expectation(x, y, weights, groups_), np.mean(draws), atol=1.e-12)
    print('Exhaustive check passed for 720 unrestricted and 12 grouped permutations.', flush=True)


def experiment(sc, coords, weights, kernel, seed, previous):
    states = sample_states(sc, seed)
    parent = {i: p for i, p, _ in sc.nodes}
    a, b = (states[[parent[v] for v in group]] for group in sc.pairs.T)
    diff = (sc.aa[a] != sc.aa[b]).astype(float)
    y, s = (kernel[sc.classes, i, a, b] for i in range(2))
    ref = kernel[-1, 0, a, b]
    test = sc.test
    d = sc.truth['rates'][:, 0]
    band = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    total = y[test].sum()
    ratio = y[test].sum(axis=1) / ref[test].sum(axis=1)
    residual = (y[test] - ref[test] * ratio[:, None]) / total
    mask = np.isfinite(coords).all(axis=1)
    rng = np.random.default_rng([seed, 32918])
    for label in LAYOUTS:
        order = np.arange(len(coords))
        if label == 'original':
            averaged = np.sum(residual * (diff[test] @ weights.T))
        else:
            blocks = groups(sc.classes if label == 'within_rate' else np.zeros(len(mask)), mask)
            order = reassign(len(coords), blocks, rng)
            if label == 'within_rate':
                np.testing.assert_array_equal(sc.classes[order], sc.classes)
            averaged = expectation(residual, diff[test], weights, blocks)
            if label == 'free':
                np.testing.assert_allclose(averaged, 0., atol=1.e-15)
        for arr in [y, s, ref]:
            np.testing.assert_allclose(arr[:, order].sum(axis=1), arr.sum(axis=1), rtol=1.e-13)
        # Undo the permutation on the predictor. The original pair and site
        # sums are then bit-identical even if a reordering would round differently.
        z = (diff[:, order] @ weights.T)[:, np.argsort(order)]
        count, mean = predictions(ref[None], z)
        score = evaluate(y, z, count[:, 0], mean[0], test, band)
        np.testing.assert_allclose(score['original'], previous.original, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(score['slope'], np.sum(residual * z[test]), rtol=0., atol=1.e-13)
        if label == 'original':
            for k, value in score.items():
                np.testing.assert_allclose(value, previous[k], rtol=0., atol=1.e-13, err_msg=k)
        yield dict(seed=seed, layout=label, exact_mean_slope=averaged, **score)


def run(tmp, previous, structures):
    rows = []
    for name, start in FIRST.items():
        sc, coords = scaffold(tmp, name, structures[name])
        weights = orientation(coords)[0]
        kernel = kernels(sc)
        original = previous.loc[previous.dataset == name].set_index('seed')
        np.testing.assert_array_equal(original.index, np.arange(start, start + 64))
        for j, (seed, row) in enumerate(original.iterrows(), 1):
            for entry in experiment(sc, coords, weights, kernel, seed, row):
                rows.append(dict(dataset=name, **entry))
            if j % 8 == 0:
                print(name, j, 'paired permutations verified.', flush=True)
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame.select_dtypes(include='number')).all().all():
        raise ValueError('Non-finite simulation results.')
    return frame


def summarize(frame):
    rng = np.random.default_rng(89713)
    rows = []
    for name in FIRST:
        df = frame[frame.dataset == name]
        weights = frequencies(64, rng, 5000)
        results = {}
        for label in LAYOUTS:
            values = df[df.layout == label].set_index('seed').sort_index()
            np.testing.assert_array_equal(values.index, np.arange(64) + FIRST[name])
            results[label] = weights @ values[METRICS].to_numpy() / 64
        for i, label in enumerate(LAYOUTS):
            for control in ['zero', *LAYOUTS[:i]]:
                diff = results[label] - results.get(control, 0.)
                for j, metric in enumerate(METRICS):
                    low, high = bounds(diff[:, j])
                    rows.append(dict(dataset=name, layout=label, control=control, metric=metric,
                                     mean=diff[0, j], low=low, high=high))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pepc', type=Path)
    parser.add_argument('pgk', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    check()
    args.out.mkdir()
    prior = pd.read_table(args.previous)
    keep = (prior.scenario == 'independent') & (prior.rates == 'omitted') & (prior.term == 'raw')
    with TemporaryDirectory() as work:
        rows = run(Path(work), prior.loc[keep], {'PEPC': args.pepc, 'PGK': args.pgk})
    rows.to_csv(args.out / 'replicates.tsv', sep='\t', index=False, float_format='%.17g')
    summarize(rows).to_csv(args.out / 'permutations.tsv', sep='\t', index=False, float_format='%.10g')
