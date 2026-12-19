"""Check frozen codon weights against known site-rate classes, before reconstruction."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.linalg import expm

from compose import COLUMNS, HERE, site_features
from adaptive import DIRECTIONS, Strength
from predict_composition import selections
from relaxed import NAMES, PIECES, segments
from calibration import calibrate, neighborhood_maps
from conditional import contrasts, geometry
from coupling import allocation_gain
from distance_profile import dispersion
from rate_oracle import kernels, sample_states, scaffold
from generator import MULTIPLIERS, background, model, sim

SEEDS = dict(PEPC=710001, PGK=720001)
RATES = ['omitted', 'partial', 'known']
ASSIGNMENTS = ['original', 'permuted']
METHODS = ['VA', 'VAP', 'VAS', 'VAPZ', 'fixed', 'wide_VA', 'wide_VAP', 'spline_VA', 'spline_VAP']


def parameters():
    primary = pd.read_table(HERE / 'weights.tsv', converters={c: float for c in COLUMNS})
    for term in PIECES:
        primary[term] = 0.
    relaxed = pd.read_table(HERE / 'relaxed_weights.tsv', converters={c: float for c in NAMES})
    table = pd.concat([primary, relaxed])
    choices = dict(selections(table, 'replication', 'unseen', 'codon'))
    return {method: choices[method] for method in METHODS}


def reference(sc, title):
    _, pi, aa, generators = model(sc.tree.parent / 'inputs' / f'{title}.alignment.fa.iqtree')
    np.testing.assert_array_equal(pi, sc.pi)
    np.testing.assert_array_equal(aa, sc.aa)
    q = generators[-1]
    assert MULTIPLIERS[-1] == 1.
    outputs = []
    for power in [0., .5, 1.]:
        matrices = []
        for m in MULTIPLIERS:
            p = expm(background(q, aa, m**power) * sim.TERMINAL_LENGTH)
            n, _ = sim.feature_kernel(p, aa)
            matrices.append(n @ n.T)
        outputs.append(matrices)
    true = kernels(sc)[:, 0]
    out = np.array(outputs)
    np.testing.assert_allclose(out[2], true, rtol=1.e-12, atol=1.e-15)
    np.testing.assert_allclose(out[0], np.broadcast_to(true[-1], true.shape), rtol=1.e-12, atol=1.e-15)
    out[2] = true
    return out


def design(sc):
    parent = {n: p for n, p, _ in sc.nodes}
    left, right = (np.array([parent[i] for i in pair]) for pair in sc.pairs.T)
    keep = left != right
    test = sc.test[keep]
    distance = sc.truth['rates'][keep[sc.test], 0]
    if np.any(distance <= 0.) or len(distance) != test.sum():
        raise ValueError('Invalid pair distances.')
    band = np.searchsorted(np.quantile(distance, [.25, .50, .75]), distance)
    contact = neighborhood_maps(len(sc.classes), sc.edges)['contact']
    return left[keep], right[keep], test, band, np.diff(contact.indptr) > 0


def features(tv, coords, test, verify=False):
    # All ancestors are known, so every available mirror is usable on
    # every pair. The structural contrast is linear in site divergence.
    avg = tv[~test].mean(axis=0, keepdims=True)
    field = contrasts(avg, np.ones_like(avg, bool), coords)
    z, active = field.effect[:, 0], field.support[0]
    if verify:
        some = tv[~test][:13]
        direct = contrasts(some, np.ones_like(some, bool), coords)
        average = contrasts(some.mean(axis=0, keepdims=True), np.ones_like(avg, bool), coords)
        np.testing.assert_allclose(direct.effect.mean(axis=1), average.effect[:, 0], atol=1.e-13)
        np.testing.assert_array_equal(direct.support, np.broadcast_to(active, some.shape))
    packing = -geometry(coords)[0]
    mapped = np.isfinite(coords).all(axis=1)
    control = packing.copy()
    control[mapped] = np.random.default_rng(5083).permutation(packing[mapped])
    x = site_features(tv, np.ones_like(tv, bool), ~test, z, active, packing, control)
    return np.where(active[:, None], segments(x), 0.), active


def outcomes(y, base, z, band):
    proposed = base * np.exp(z)
    proposed *= base.sum() / proposed.sum()
    return score_prediction(y, base, proposed, band)


def score_prediction(y, base, proposed, band):
    truth, original, fitted = (x.sum(axis=1) for x in [y, base, proposed])
    mass = truth.sum()
    np.testing.assert_allclose(fitted.sum(), original.sum(), rtol=1.e-12)
    count = (truth @ np.log(fitted / original) - (fitted - original).sum()) / mass
    allocation = allocation_gain(y, base, proposed).sum() / mass
    joint = ((y * np.log(proposed / base)).sum() - (proposed - base).sum()) / mass
    np.testing.assert_allclose(count + allocation, joint, rtol=1.e-11, atol=1.e-13)
    q = np.log(np.bincount(band, weights=truth) / np.bincount(band, weights=fitted))
    return dict(count_gain=count, allocation_gain=allocation, joint_gain=joint, pooled=np.log(mass / fitted.sum()),
                contrast=q[0]-q[-1], abs_log_ratio=abs(q[0]-q[-1]), profile_rms=dispersion(q)[0])


def estimates(exposures, x, global_tv, test, band, weights, adaptive=False):
    truth = exposures[2]
    for label, base in zip(RATES, exposures, strict=True):
        fit = calibrate(truth[~test], base[~test], [global_tv[~test]])
        initial = base[test] * fit.factors([global_tv[test]])
        if label == 'known':
            np.testing.assert_allclose(initial, truth[test], rtol=1.e-12, atol=1.e-15)
        if adaptive:
            train = base[~test] * fit.factors([global_tv[~test]])
            background = np.ones_like(train, bool)
            focal = np.ones_like(initial, bool)
        for method, coef in weights.items():
            row = outcomes(truth[test], initial, x @ coef, band)
            if label == 'known' and max(row[k] for k in ['count_gain', 'allocation_gain', 'joint_gain']) > 1.e-12:
                raise AssertionError('A predicted distribution beat the exact reference.')
            yield dict(rates=label, model=method, slope=fit.beta[0], **row)
            if not adaptive or method not in DIRECTIONS:
                continue
            z = x @ coef
            learned = Strength.fit(truth[~test], train, z, background)
            joint, split = learned.apply(initial, z, focal)
            np.testing.assert_allclose(joint / joint.sum(axis=1, keepdims=True),
                                       split / split.sum(axis=1, keepdims=True), rtol=1.e-12)
            if label == 'known':
                assert learned == Strength(0., 0.)
            for name, adjusted in [('joint_', joint), ('split_', split)]:
                gain = score_prediction(truth[test], initial, adjusted, band)
                yield dict(rates=label, model=name + method, slope=fit.beta[0],
                           t=learned.site, u=learned.pair, **gain)


def replicates(sc, coords, title, count, pilot, adaptive=False):
    table, weights = reference(sc, title), parameters()
    weights = dict(none=np.zeros(len(NAMES)), **weights)
    left, right, test, band, graph = design(sc)
    print(title, 'eligible pairs', test.sum(), 'focal', (~test).sum(), 'background', flush=True)
    start = SEEDS[title] - (1000 if pilot else 0)
    for i, seed in enumerate(range(start, start + count)):
        states = sample_states(sc, seed)
        a, b = states[left], states[right]
        mismatch = (sc.aa[a] != sc.aa[b]).astype(float)
        raw = table[:, sc.classes, a, b]
        perm = np.arange(len(sc.classes))
        for assignment in ASSIGNMENTS:
            tv = np.ascontiguousarray(mismatch[:, perm])
            exposures = np.ascontiguousarray(raw[:, :, perm])
            np.testing.assert_allclose(exposures.sum(axis=2), raw.sum(axis=2), rtol=1.e-12)
            global_tv = (tv.sum(axis=1, keepdims=True) - tv) / (tv.shape[1] - 1)
            global_tv[:, ~graph] = -1.
            x, active = features(tv, coords, test, verify=i == 0)
            for row in estimates(exposures, x, global_tv, test, band, weights, adaptive):
                yield dict(dataset=title, seed=seed, assignment=assignment, **row)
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
    parser.add_argument('--adaptive', action='store_true', help='Include two adaptive strengths per direction.')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results = []
    with TemporaryDirectory() as tmp:
        for key, source in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            case, xyz = scaffold(Path(tmp), key, source)
            results.extend(replicates(case, xyz, key, 2 if args.pilot else 64, args.pilot, args.adaptive))
    pd.DataFrame(results).to_csv(args.out, sep='\t', index=False, mode='x', float_format='%.17g')
