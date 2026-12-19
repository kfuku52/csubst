"""Test attenuated and fixed sequence/packing effects against known conditional means."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from all_sites import divergence, structural, unmasked_fold
from compose import HERE
from fit_all_sites import load_weights
from predict_all_sites import METHODS, moved
from shrinkage import BackgroundFit
from known_rates import RATES, design, reference, scaffold
from sampling import observations, sample_states, score

FIRST = {'PEPC': 910001, 'PGK': 920001}
SOURCES = ['conditional', 'sampled']
PROPOSALS = ['raw', 'global', *METHODS, 'damped_global', *['damped_' + k for k in METHODS]]


def predictions(base, g, test, fold, fit, weights):
    yield 'raw', base[test]
    for prefix, slope, coefs in [('', fit.raw, weights), ('damped_', fit.damped, fit.scale(weights))]:
        profile = base[test] * slope.factors([g[test]])
        yield prefix + 'global', profile
        for method, totals, matrix in moved(profile, fold, coefs):
            if matrix is None:
                matrix = profile * (totals / profile.sum(axis=1))[:, None]
            np.testing.assert_allclose(matrix.sum(axis=1), totals, rtol=1.e-12)
            np.testing.assert_allclose(matrix.sum(), profile.sum(), rtol=1.e-12)
            yield prefix + method, matrix


def estimate(truth, sampled, base, g, test, fold, band, weights, exact):
    known, start = truth[test], base[test]
    original = score(known, start, start, band)
    for source, response in zip(SOURCES, (truth, sampled), strict=True):
        training = response[~test]
        fit = BackgroundFit.fit(training, base[~test], g[~test], np.ones_like(training, bool), fold.x, weights)
        if exact and source == 'conditional':
            assert fit.h == 0. and fit.damped.beta[0] == 0.
        for name, matrix in predictions(base, g, test, fold, fit, weights):
            if exact and source == 'conditional' and name.startswith('damped_'):
                np.testing.assert_allclose(matrix, known, rtol=1.e-12, atol=1.e-15)
            # Global decay normalizes over the training pairs. Its focal
            # mass can differ from raw. Score shape at equal mass, then
            # add back the Poisson change of the total to both scores.
            ratio = matrix.sum() / start.sum()
            stat = score(known, start * ratio, matrix, band)
            level = np.log(ratio) - (matrix.sum() - start.sum()) / known.sum()
            stat['count_gain'] += level
            stat['joint_gain'] += level
            np.testing.assert_allclose([original['pair_loss'] - stat['pair_loss'],
                                        original['joint_loss'] - stat['joint_loss']],
                                       [stat['count_gain'], stat['joint_gain']], rtol=1.e-11, atol=1.e-12)
            if exact and max(stat[k] for k in ['count_gain', 'allocation_gain', 'joint_gain']) > 1.e-12:
                raise AssertionError('A model beat the generating probabilities.')
            yield dict(source=source, model=name, matches=sampled[~test].sum(), **fit.parameters(), **stat)


def replicates(sc, coords, title, pilot):
    table = reference(sc, title)
    weights = load_weights(HERE / 'all_weights.tsv')['codon']
    left, right, test, band, _ = design(sc)
    mapping = structural(coords)
    start = FIRST[title] - (1000 if pilot else 0)
    count = 2 if pilot else 64
    for i, seed in enumerate(range(start, start + count)):
        states = sample_states(sc, seed)
        a, b = states[left], states[right]
        tv = (sc.aa[a] != sc.aa[b]).astype(float)
        valid = np.ones_like(tv, bool)
        fold = unmasked_fold(tv, valid, ~test, test, mapping)
        g = divergence(tv, valid)
        expected = table[:, sc.classes, a, b]
        sampled = observations(sc, states, seed)
        for name, base in zip(RATES, expected, strict=True):
            rows = estimate(expected[2], sampled, base, g, test, fold, band, weights, name == 'known')
            for row in rows:
                yield dict(dataset=title, seed=seed, rates=name, **row)
        if i % 8 == 7 or i+1 == count:
            print(title, i+1, 'of', count, 'verified', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ['pepc', 'pgk', 'out']:
        cli.add_argument(key, type=Path)
    cli.add_argument('--pilot', action='store_true')
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results = []
    with TemporaryDirectory() as tmp:
        for name, path in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            case, xyz = scaffold(Path(tmp), name, path.resolve())
            results.extend(replicates(case, xyz, name, args.pilot))
    pd.DataFrame(results).to_csv(args.out, sep='\t', index=False, mode='x', float_format='%.17g')
