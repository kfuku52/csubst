"""Separate omitted N rate variation and spatial dependence given true parental states."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from signed import REPORTS, SIGNED
from geometry import atoms
from smooth import contrasts
from oracle import COUPLING, MULTIPLIERS, agreements, build_inputs, conditional, kernels, neighborhood_maps, prepare
from oracle import sample_states
from coupling import allocation_gain

FIRST = {'PEPC': 610001, 'PGK': 620001}
SCENARIOS = ['independent', 'random', 'spatial']
GRID = np.array(SIGNED)


def orientation(xyz):
    """For known states the denominator never depends on the pair."""
    mapped = np.isfinite(xyz).all(axis=1)
    distance = cdist(xyz, xyz)
    rng = np.random.default_rng(73129)
    matrix = np.zeros((2, len(xyz), len(xyz)))
    for i in np.flatnonzero(mapped):
        lag = np.arange(3, min(i + 1, len(xyz) - i))
        lag = lag[mapped[i - lag] & mapped[i + lag]]
        if not len(lag):
            continue
        low = np.exp(-.5 * (distance[i, i-lag] / 8.)**2)
        high = np.exp(-.5 * (distance[i, i+lag] / 8.)**2)
        diff = (low - high) / (1. + (low + high).sum())
        values = np.stack([diff, diff * rng.choice([-1., 1.], size=len(lag))])
        matrix[:, i, i-lag] = -values
        matrix[:, i, i+lag] = values
    np.testing.assert_allclose(matrix.sum(axis=2), 0., atol=1.e-14)
    return matrix


def contexts(mismatch, linear, test):
    for i, suffix in enumerate(['', '_swap']):
        z = mismatch @ linear[i].T
        mean = z[~test].mean(axis=0)
        yield 'raw' + suffix, z
        yield 'background' + suffix, np.broadcast_to(mean, z.shape)
        yield 'centered' + suffix, z - mean


def predictions(reference, z):
    total = reference.sum(axis=2)
    if (total <= 0).any():
        raise ValueError('Every pair needs positive N reference mass.')
    predicted = np.empty((len(GRID), *total.shape))
    predicted[0] = total
    ez = np.einsum('ips,ps->ip', reference, z) / total
    for i in range(1, len(GRID), 2):
        assert GRID[i] == -GRID[i+1]
        w = np.exp(GRID[i] * z)
        predicted[i] = np.einsum('ips,ps->ip', reference, w)
        np.reciprocal(w, out=w)
        predicted[i+1] = np.einsum('ips,ps->ip', reference, w)
    return predicted, ez


def evaluate(y, z, estimates, mean, test, band, *, exact=False):
    mass = y.sum(axis=1)
    obs = mass[test]
    original = estimates[0]
    per_pair = np.einsum('ij,ij->i', y, z)
    gain = GRID[:, None] * per_pair - np.log(estimates / original) * mass
    train = gain[:, ~test].sum(axis=1) / mass[~test].sum()
    k = int(np.argmax(train))
    slope = (per_pair[test] - obs * mean[test]).sum() / obs.sum()
    if exact:
        np.testing.assert_allclose([train[k], slope], 0., atol=1.e-12)
        k = 0
    allocation = gain[k, test].sum() / obs.sum()
    ref = original[test]
    pred = estimates[k, test].copy()
    pred *= ref.sum() / pred.sum()
    np.testing.assert_allclose(pred.sum(), ref.sum(), rtol=1.e-13)
    count = (obs @ np.log(pred / ref) - (pred - ref).sum()) / obs.sum()

    def contrast(expected):
        return np.log(obs[band == 0].sum() / expected[band == 0].sum()) - np.log(
            obs[band == 3].sum() / expected[band == 3].sum())

    before, after = contrast(ref), contrast(pred)
    return dict(slope=slope, gamma=GRID[k], train=train[k], allocation_gain=allocation, count_gain=count,
                original=before, corrected=after, reduction=abs(before) - abs(after))


def trial(sc, seed, table, graphs, mapped, linear, check=None):
    states = sample_states(sc, seed)
    parent = {i: p for i, p, _ in sc.nodes}
    left, right = (states[[parent[v] for v in group]] for group in sc.pairs.T)
    equal = sc.aa[left] == sc.aa[right]
    maps = agreements(equal, graphs, mapped)
    tv = np.logical_not(equal).astype(float)
    true = table[sc.classes, 0, left, right]
    flat = table[-1, 0, left, right]
    assert MULTIPLIERS[-1] == 1.
    excess = COUPLING * table[sc.classes, 3, left, right]
    mixed = true + maps['all_random'] * excess
    random_flat = flat + maps['all_random'] * COUPLING * table[-1, 3, left, right]
    observations = [true, mixed, true + maps['contact'] * excess]
    reference = np.stack([true, flat, mixed, random_flat])
    if check is not None:
        _, original, _, _, shared = conditional(sc, states, table, graphs, mapped)
        np.testing.assert_array_equal(original, true)
        np.testing.assert_array_equal(shared * COUPLING, excess)
        quick, _ = contrasts(tv[:4], np.ones_like(tv[:4], dtype=bool), check)
        for idx, term in enumerate(['gauss_8', 'swap_8']):
            np.testing.assert_allclose(tv[:4] @ linear[idx].T, quick[term], atol=1.e-13)
    d = sc.truth['rates'][:, 0]
    band = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    for term, z in contexts(tv, linear, sc.test):
        counts, means = predictions(reference, z)
        for j, y in enumerate(observations):
            for r, label in enumerate(['known', 'omitted']):
                index = (0 if j == 0 else 2) + r
                exact = j < 2 and r == 0
                result = evaluate(y, z, counts[:, index], means[index], sc.test, band, exact=exact)
                if check is not None:
                    b = reference[index, sc.test]
                    e = b * np.exp(result['gamma'] * z[sc.test])
                    score = allocation_gain(y[sc.test], b, e).sum() / y[sc.test].sum()
                    np.testing.assert_allclose(score, result['allocation_gain'], atol=1.e-12)
                yield dict(seed=seed, scenario=SCENARIOS[j], rates=label, term=term, **result)


def scaffold(tmp, name, structure):
    build_inputs(tmp, name)
    sc = prepare(tmp, name)
    ref = pd.read_table(Path(__file__).with_name('development_geometry.tsv')).set_index('gene')
    source = REPORTS.parent / 'csubst/dataset' / f'{name}.alignment.fa'
    tip = 'Flaveria_australasica_Z25853' if name == 'PEPC' else 'Homo_sapiens_ENSG00000102144'
    length, sites, xyz, _, _, edges, hashes = atoms(structure, 'A', tip, source)
    assert length == len(sc.classes) and hashes['ca_sha256'] == ref.loc[name, 'ca_sha256']
    np.testing.assert_allclose(edges, sc.edges, rtol=0., atol=5.01e-9)
    coords = np.full((length, 3), np.nan)
    coords[sites] = xyz
    return sc, coords


def run(tmp, name, structure, start, n):
    sc, coords = scaffold(tmp, name, structure)
    linear = orientation(coords)
    table = kernels(sc)
    graphs = neighborhood_maps(len(coords), sc.edges)
    mapped = np.unique(sc.edges[['site_a', 'site_b']].to_numpy()) - 1
    for i in range(n):
        check = coords if i == 0 else None
        for row in trial(sc, start + i, table, graphs, mapped, linear, check=check):
            yield dict(dataset=name, **row)
        if (i+1) % 4 == 0 or i+1 == n:
            print(name, i+1, 'of', n, 'draws verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pepc', type=Path)
    parser.add_argument('pgk', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true', help='Use two disjoint implementation seeds per protein.')
    args = parser.parse_args()
    results = []
    count = 2 if args.pilot else 64
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory() as work:
        for dataset, path in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            first = FIRST[dataset] - (1000 if args.pilot else 0)
            results.extend(run(Path(work), dataset, path, first, count))
    frame = pd.DataFrame(results)
    assert len(frame) == count * 2 * 3 * 2 * 6
    if not np.isfinite(frame.select_dtypes(include='number')).all().all():
        raise ValueError('Invalid simulation results.')
    frame.to_csv(args.output, sep='\t', index=False, float_format='%.17g', mode='x')
