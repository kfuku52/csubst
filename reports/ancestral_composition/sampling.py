"""Isolate sampling of background matches, keeping parent states and focal expectations exact."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import kl_div

from adaptive import DIRECTIONS, METHODS, Strength
from known_rates import (ASSIGNMENTS, RATES, SEEDS, design, features, parameters, reference, scaffold,
                         score_prediction)
from calibration import calibrate
from generator import simulate
from rate_oracle import sample_states

VARIANTS = ['none', *DIRECTIONS, *METHODS]
SOURCES = ['conditional', 'fixed_global', 'sampled']


def observations(sc, states, seed):
    """Generate one observation per tip, reused across all pairs, and compare to the earlier simulator."""
    parents = {i: p for i, p, _ in sc.nodes}
    u, v = sc.pairs.T
    a, b = (np.array([parents[j] for j in ids]) for ids in [u, v])
    keep = a != b
    amino = sc.aa[states]
    changes = (amino[u] != amino[a]) & (amino[v] != amino[b])
    matches = changes & (amino[u] == amino[v])
    tips, original = simulate(sc, 'rates', seed)
    for tip, value in tips.items():
        np.testing.assert_array_equal(states[tip], value)
    np.testing.assert_array_equal(matches[sc.test].sum(axis=1), original[:, 0])
    return matches[keep].astype(float)


def score(y, base, proposed, band):
    row = score_prediction(y, base, proposed, band)
    pair = kl_div(y.sum(axis=1), proposed.sum(axis=1)).sum() / y.sum()
    joint = kl_div(y, proposed).sum() / y.sum()
    return dict(**row, pair_loss=pair, joint_loss=joint)


def predict(y, obs, ref, train_x, global_tv, test, band, weights):
    exact = calibrate(y[~test], ref[~test], [global_tv[~test]])
    noisy = calibrate(obs[~test], ref[~test], [global_tv[~test]])
    for source in SOURCES:
        response = (y if source == 'conditional' else obs)[~test]
        fit = noisy if source == 'sampled' else exact
        b = ref[~test] * fit.factors([global_tv[~test]])
        target, initial = y[test], ref[test] * fit.factors([global_tv[test]])
        mask, focal = np.ones_like(b, bool), np.ones_like(initial, bool)
        info = dict(source=source, slope=fit.beta[0], matches=obs[~test].sum(), mass=y[~test].sum())
        original = score(target, initial, initial, band)
        yield dict(model='none', **info, **original)
        for term, coef in weights.items():
            z = train_x @ coef
            strength = Strength.fit(response, b, z, mask)
            joint, split = strength.apply(initial, z, focal)
            fixed, _ = Strength(1., 1.).apply(initial, z, focal)
            for key, estimate in [(term, fixed), ('joint_' + term, joint), ('split_' + term, split)]:
                result = score(target, initial, estimate, band)
                np.testing.assert_allclose([original['pair_loss'] - result['pair_loss'],
                                            original['joint_loss'] - result['joint_loss']],
                                           [result['count_gain'], result['joint_gain']], atol=1.e-12, rtol=1.e-11)
                params = {} if key == term else dict(t=strength.site, u=strength.pair)
                yield dict(model=key, **info, **params, **result)


def replicates(sc, coords, title, pilot):
    table = reference(sc, title)
    weights = {k: v for k, v in parameters().items() if k in DIRECTIONS}
    left, right, test, band, graph = design(sc)
    start = SEEDS[title] - (1000 if pilot else 0)
    count = 2 if pilot else 64
    for i, seed in enumerate(range(start, start + count)):
        states = sample_states(sc, seed)
        a, b = states[left], states[right]
        mismatch = (sc.aa[a] != sc.aa[b]).astype(float)
        raw = table[:, sc.classes, a, b]
        matches = observations(sc, states, seed)
        perm = np.arange(len(sc.classes))
        for assignment in ASSIGNMENTS:
            tv = np.ascontiguousarray(mismatch[:, perm])
            exposures = np.ascontiguousarray(raw[:, :, perm])
            obs = np.ascontiguousarray(matches[:, perm])
            np.testing.assert_array_equal(obs.sum(axis=1), matches.sum(axis=1))
            g = (tv.sum(axis=1, keepdims=True) - tv) / (tv.shape[1] - 1)
            g[:, ~graph] = -1.
            x, active = features(tv, coords, test)
            for rates, base in zip(RATES, exposures, strict=True):
                for row in predict(exposures[2], obs, base, x, g, test, band, weights):
                    yield dict(dataset=title, seed=seed, assignment=assignment, rates=rates, **row)
            if assignment == 'original':
                perm[active] = np.random.default_rng(900000 + seed).permutation(perm[active])
        if i % 8 == 7 or i+1 == count:
            print(title, i+1, 'of', count, 'checked', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pepc', type=Path)
    parser.add_argument('pgk', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results = []
    with TemporaryDirectory() as tmp:
        for key, source in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            case, xyz = scaffold(Path(tmp), key, source)
            results.extend(replicates(case, xyz, key, args.pilot))
    pd.DataFrame(results).to_csv(args.out, sep='\t', index=False, mode='x', float_format='%.17g')
