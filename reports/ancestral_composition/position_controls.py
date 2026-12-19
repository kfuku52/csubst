"""Evaluate a fixed packing coefficient under repeated changes of its location."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from all_sites import (BASES, KEY, calibrate, coordinates, counts, divergence,
                       parent_distance, structural, unmasked_fold)
from predict_shrinkage import HERE, SAMPLES, setup, weights_for
from distance_profile import dispersion

DRAWS = 199
CONTROLS = ['free', 'rotation', 'matched']
PAIR = ['abs_log_ratio', 'profile_rms', 'count_gain', 'odds_gain']
METRICS = [*PAIR, 'site_after_global', 'site_after_raw']
DIAGNOSTICS = ['changed', 'displacement']
PREFIX = ['VA', 'VAP']


def stream(panel, gene, n, draws=DRAWS):
    name = (panel + '/' + gene).encode()
    seed = int.from_bytes(hashlib.sha256(name).digest()[:8], 'little')
    rng = np.random.default_rng([44681, seed])
    return rng.random((n, draws)), rng.random(draws)


def strata(x):
    def assign(z, n):
        # Centering can move an exact decile boundary by a few ulps.
        edges = np.arange(1, n) / n - .5
        return np.searchsorted(edges, z + 4 * np.finfo(float).eps, side='right')
    return 4 * assign(x[:, 0], 10) + assign(x[:, 1], 4)


def layouts(x, eligible, priorities, uniform):
    """Order packing ranks without moving unmapped or unsupported sites."""
    p = x[:, 2]
    if np.any(p[~eligible]) or not np.isfinite(x).all():
        raise ValueError('Invalid support for a packing rank.')
    out = np.zeros((len(p), len(CONTROLS), len(uniform)))
    ii = np.flatnonzero(eligible)
    if len(ii):
        out[ii, 0] = p[ii][np.argsort(priorities[ii], axis=0)]
        shift = (1 + np.floor(uniform * (len(ii) - 1))).astype(int)
        out[ii, 1] = p[ii][(np.arange(len(ii))[:, None] - shift) % len(ii)]
        groups = strata(x[ii])
        for k in np.unique(groups):
            jj = ii[groups == k]
            out[jj, 2] = p[jj][np.argsort(priorities[jj], axis=0)]
    delta = np.abs(out - p[:, None, None])
    audit = np.stack([(delta != 0.).sum(axis=0), delta.sum(axis=0)], axis=-1)
    return np.column_stack((p, out.reshape(len(p), -1))), audit


def linear_predictors(x, p, weights, objective):
    """One VA reference, then VAP with its true and alternative layouts."""
    va, vap = [weights[objective + '_' + k] for k in PREFIX]
    np.testing.assert_array_equal(va[2:], 0.)
    if vap[3] != 0.:
        raise ValueError('P and S are mutually exclusive.')
    return np.column_stack((x[:, :2] @ va[:2], (x[:, :2] @ vap[:2])[:, None] + p * vap[2]))


def conditional(b, y, active, z):
    """Sum the conditional score over pairs without expanding the draw dimension per cell."""
    if np.any((y > 0.) & (b == 0.)):
        return np.full(z.shape[1], np.nan)
    original = b.sum(axis=1)
    altered = np.where(active, b, 0.) @ np.exp(z) + np.where(active, 0., b).sum(axis=1, keepdims=True)
    change = np.divide(altered, original[:, None], where=original[:, None] > 0., out=np.ones_like(altered))
    return np.where(active, y, 0.).sum(axis=0) @ z - y.sum(axis=1) @ np.log(change)


def direct(b, active, z):
    original = b.sum(axis=1, keepdims=True)
    traits = np.where(active, b, 0.) @ z
    proposed = original * np.exp(np.divide(traits, original, out=np.zeros_like(traits), where=original > 0.))
    if original.sum():
        proposed *= original.sum() / proposed.sum(axis=0)
    np.testing.assert_allclose(proposed.sum(axis=0), original.sum(), atol=1.e-14, rtol=1.e-12)
    return proposed


def pair_scores(n, s, e, original, es, bands):
    """Columns index different prediction rules on the same pairs."""
    def change(obs, new, old):
        used = obs > 0.
        if (old[used] <= 0.).any() or (new[used] <= 0.).any():
            return np.full(new.shape[1], np.nan)
        return obs[used] @ np.log(new[used] / old[used, None])

    mass = n.sum() or np.nan
    diff = change(n, e, original)
    count = (diff - (e - original[:, None]).sum(axis=0)) / mass
    odds = (diff - change(n + s, e + es[:, None], original + es)) / mass
    if np.any((es == 0.) & (s > 0.)):
        odds[:] = np.nan
    groups = (bands[None, :] == np.arange(4)[:, None]).astype(float)
    num = (groups @ n) * (groups @ es)
    denom = (groups @ e) * (groups @ s)[:, None]
    ok = (denom > 0.) & (num[:, None] > 0.)
    logs = np.log(np.divide(num[:, None], denom, where=ok, out=np.full_like(denom, np.nan)))
    return np.column_stack((np.abs(logs[0] - logs[-1]), dispersion(logs.T)[:, 0], count, odds))


def measure(panel, gene, cb, y, primary, profiles, folds, eligible, weights, draws=DRAWS):
    priorities, uniform = stream(panel, gene, y.shape[1], draws)
    k = len(PREFIX) + len(CONTROLS) * draws
    rows = np.full((len(BASES), len(y), k), np.nan)
    site = np.zeros((len(BASES), k, 2))
    audit = np.zeros((len(CONTROLS), draws, len(DIAGNOSTICS)))
    for fold, mask in zip(folds, eligible, strict=True):
        ids = fold.ids
        p, loc = layouts(fold.x, mask, priorities, uniform)
        audit += loc
        for i, label in enumerate(BASES):
            b = profiles[label][ids]
            z = linear_predictors(fold.x, p, weights[label], 'pair')
            rows[i, ids] = direct(b, fold.active, z)
            z = linear_predictors(fold.x, p, weights[label], 'site')
            for j, profile in enumerate([b, primary[label][ids]]):
                site[i, :, j] += conditional(profile, y[ids], fold.active, z)
    if not np.isfinite(rows).all():
        raise ValueError('Invalid or missing prediction.')
    n, s = (cb[name].to_numpy() for name in ['OCNany2spe', 'OCSany2spe'])
    np.testing.assert_allclose(n, y.sum(axis=1), atol=1.e-12, rtol=1.e-9)
    band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
    results = []
    for i, label in enumerate(BASES):
        es = cb['codon_ECS' if label == 'codon' else 'ECSany2spe'].to_numpy()
        pair = pair_scores(n, s, rows[i], primary[label].sum(axis=1), es, band)
        results.append(np.column_stack((pair, site[i] / (n.sum() or np.nan))))
    cells = sum(mask.sum() for mask in eligible)
    return dict(values=np.stack(results), audit=audit / (cells or np.nan), mapped=cells)


def analyse(root, panel, coords):
    cb, y, primary, parent = counts(root)
    pairs = cb[KEY].to_numpy()
    tv, valid = parent_distance(parent, pairs)
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    jobs = cb[['fold_a', 'fold_b']].to_numpy()
    profiles = {k: np.empty_like(y) for k in BASES}
    eligible, folds = [], []
    for job in np.unique(jobs, axis=0):
        train = ~np.isin(jobs, job).any(axis=1)
        test = (jobs == job).all(axis=1)
        if not train.any() or np.isin(pairs[train], pairs[test]).any():
            raise ValueError('Invalid training pairs.')
        folds.append(unmasked_fold(tv, valid, train, test, mapping))
        # A middle rank can also be zero. Retain these positions in the permutations.
        eligible.append(mapping[0] & valid[train].any(axis=0))
        for key, b in primary.items():
            fit = calibrate(y[train], b[train], [g[train]])
            profiles[key][test] = b[test] * fit.factors([g[test]])
    return measure(panel, root.name, cb, y, primary, profiles, folds, eligible, weights_for(root.name, panel))


def verify(results, old):
    if results['values'].shape != (len(BASES), len(PREFIX) + len(CONTROLS) * DRAWS, len(METRICS)):
        raise ValueError('Unexpected shape of scores.')
    if results['audit'].shape != (len(CONTROLS), DRAWS, len(DIAGNOSTICS)):
        raise ValueError('Unexpected shape of displacement diagnostics.')
    for i, label in enumerate(BASES):
        sub = old[old.baseline == label].set_index('model')
        for j, k in enumerate(PREFIX):
            expected = sub.loc['pair_' + k, PAIR].to_numpy(float)
            np.testing.assert_allclose(results['values'][i, j, :len(PAIR)], expected, rtol=1.e-9, atol=1.e-12)
            gain = sub.loc['site_' + k, 'allocation_gain'] - sub.loc['global', 'allocation_gain']
            np.testing.assert_allclose(results['values'][i, j, -2], gain, rtol=1.e-9, atol=1.e-10)


def run(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    source = pd.read_table(HERE / 'shrink_genes.tsv')
    files = [Path(__file__), HERE / 'all_weights.tsv', HERE / 'all_sites.py', HERE / 'compose.py']
    fingerprint = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    for panel in args.panels:
        genes, coords = setup(panel)
        root = getattr(args, panel).resolve()
        for gene in genes:
            if args.gene and gene not in args.gene:
                continue
            old = source[(source.panel == panel) & (source.dataset == gene)]
            path = out / f'{panel}-{gene}.npz'
            if not path.is_file():
                with TemporaryDirectory(dir=out) as tmp, chdir(tmp), path.with_suffix('.log').open('w') as log, \
                        redirect_stdout(log), redirect_stderr(log):
                    results = analyse(root / gene, panel, coords)
                    verify(results, old)
                    target = Path(tmp) / path.name
                    np.savez_compressed(target, **results, panel=panel, gene=gene, fingerprint=fingerprint)
                    target.replace(path)
            with np.load(path, allow_pickle=False) as data:
                if str(data['panel']) != panel or str(data['gene']) != gene or str(data['fingerprint']) != fingerprint:
                    raise ValueError('Wrong gene, panel or source.')
                verify(data, old)
            print(panel, gene, 'verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in [*SAMPLES, 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--panels', choices=SAMPLES, nargs='+', default=SAMPLES)
    parser.add_argument('--gene', nargs='+')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
