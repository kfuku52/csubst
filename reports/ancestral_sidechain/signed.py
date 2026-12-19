"""Compute signed local effects and the exact spread over randomized orientations."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from allocation_bounds import enclosure
from smooth import BASES, GRID, REPORTS, background, coordinates, curves

TERMS = ('raw', 'swap', 'centered', 'centered_swap', 'background', 'background_swap')
SIGNED = (0., *[sign * t for t in GRID[1:] for sign in (1., -1.)])


def folds(group):
    levels, index = np.unique(group, axis=0, return_inverse=True)
    train = np.array([[not set(a).intersection(b) for b in levels] for a in levels])
    return index.ravel(), train.astype(float)


def center(z, residual, valid, index, train):
    """Apply held-out site centering to z and the transpose of that map to the residual."""
    def sums(x):
        return np.stack([np.bincount(index, weights=w, minlength=len(train)) for w in x.T], axis=1)

    count = train @ np.bincount(index, weights=valid, minlength=len(train))
    inverse = np.divide(1., count, out=np.zeros_like(count), where=count > 0)[:, None]
    keep = (valid & (count[index] > 0))[:, None]
    mean = inverse * (train @ sums(z * valid[:, None]))
    centered = (z - mean[index]) * keep
    masked = residual * keep
    mean_dual = valid[:, None] * (train.T @ (inverse * sums(masked)))[index]
    return centered, masked - mean_dual, mean[index] * keep, mean_dual


def residuals(predictions, y):
    total = y.sum()
    result = []
    for base in BASES:
        b = predictions[base]
        if total <= 0. or ((y > 0.) & (b <= 0.)).any():
            # Suppress the derivative diagnostic for undefined allocation scores.
            result.append(np.zeros_like(b))
            continue
        mass = b.sum(axis=1)
        scale = np.divide(y.sum(axis=1), mass, out=np.zeros_like(mass), where=mass > 0)
        result.append((y - b * scale[:, None]) / total)
    return np.stack(result)


def oriented(tv, valid, xyz, group, residual, *, retained=None, support=None):
    """Each random orientation is shared by all pairs at a fixed center and offset."""
    index, train = folds(group)
    rng = np.random.default_rng(73129)
    mapped = np.isfinite(xyz).all(axis=1)
    distances = cdist(xyz, xyz)
    divergence, eligible = np.ascontiguousarray(tv.T), np.ascontiguousarray(valid.T)
    result = np.zeros((len(TERMS), tv.shape[1], len(tv)))
    stats = np.zeros((3, len(TERMS) // 2 * len(BASES)))
    for i in np.flatnonzero(mapped):
        lag = np.arange(3, min(i + 1, tv.shape[1] - i))
        lag = lag[mapped[i - lag] & mapped[i + lag]]
        if not len(lag):
            continue
        left, right = i - lag, i + lag
        flips = rng.choice([-1., 1.], size=len(lag))
        a = np.exp(-.5 * (distances[i, left] / 8.)**2)
        b = np.exp(-.5 * (distances[i, right] / 8.)**2)
        ok = eligible[left] & eligible[right] & eligible[i]
        if support is not None:
            support[:, i] = ok.any(axis=0)
        denominator = 1. + (a + b) @ ok
        diff = divergence[right] - divergence[left]
        diff[~ok] = 0.
        z = (diff.T @ np.column_stack([a - b, flips * (a - b)])) / denominator[:, None]
        r = residual[:, :, i].T
        centered, adjoint, mean, mean_dual = center(z, r, ok.any(axis=0), index, train)
        result[:, i] = np.column_stack([z, centered, mean]).T
        responses = np.column_stack([r, adjoint, mean_dual])
        contribution = (a - b)[:, None] * (diff @ (responses / denominator[:, None]))
        stats[0] += contribution.sum(axis=0)
        stats[1] += flips @ contribution
        stats[2] += (contribution**2).sum(axis=0)
        if retained is not None:
            retained.append(contribution)
    stats[2] = np.sqrt(stats[2])
    effects = {k: v.T for k, v in zip(TERMS, result, strict=True)}
    diagnostics = []
    for j, key in enumerate(TERMS[::2]):
        for shift in [0, 1]:
            direct = np.einsum('gpi,pi->g', residual, result[2*j+shift].T)
            np.testing.assert_allclose(direct, stats[shift, j*len(BASES):(j+1)*len(BASES)], atol=1.e-12, rtol=1.e-10)
        for k, base in enumerate(BASES):
            slope, swapped, sd = stats[:, j*len(BASES) + k]
            diagnostics.append(dict(baseline=base, term=key, slope=slope, swapped=swapped, orientation_sd=sd))
    return effects, diagnostics


def signed_curves(cb, y, predictions, effect):
    for sign in [1., -1.]:
        for row in curves(cb, y, predictions, {k: sign * v for k, v in effect.items()}):
            if sign < 0. and row['gamma'] == 0.:
                continue
            row['gamma'] *= sign
            yield row


def compare(table, previous, diagnostics):
    for name, orig in [('raw', 'gauss_8'), ('swap', 'swap_8')]:
        keys = ['baseline', 'subset', 'gamma']
        a = table[(table.term == name) & (table.gamma >= 0)].set_index(keys).sort_index()
        b = previous[previous.term == orig].set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        columns = ['q1', 'q2', 'q3', 'q4', 'count_gain', 'allocation_gain', 'odds_gain']
        np.testing.assert_allclose(a[columns], b[columns], rtol=1.e-9, atol=1.e-12)
    for row in diagnostics:
        sample = table[(table.baseline == row['baseline']) & (table.subset == 'all')]
        gains = sample[sample.term == row['term']].set_index('gamma').allocation_gain
        if not np.isfinite(gains).all():
            row.update(slope=np.nan, swapped=np.nan, orientation_sd=np.nan)
        elif row['term'] != 'centered':
            bound = enclosure(gains.loc[list(GRID)].to_numpy())
            assert bound['slope_low'] - 1.e-11 <= row['slope'] <= bound['slope_high'] + 1.e-11


def run(root, previous, out, ref, coords):
    with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (root.name + '.log')).open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        cb, y, predictions, tv, valid = background(root)
        xyz = coordinates(root, ref, y.shape[1], coords)
        residual = residuals(predictions, y)
        effect, diagnostics = oriented(tv, valid, xyz, cb[['fold_a', 'fold_b']].to_numpy(), residual)
        table = pd.DataFrame(signed_curves(cb, y, predictions, effect))
        compare(table, pd.read_table(previous), diagnostics)
        for suffix, data in [('.slopes.tsv', pd.DataFrame(diagnostics)), ('.tsv', table)]:
            data.insert(0, 'dataset', root.name)
            partial = Path(root.name + suffix)
            data.to_csv(partial, sep='\t', index=False, na_rep='NA', float_format='%.17g')
            partial.replace(out / partial)
    print(root.name, len(cb), 'pairs and signed derivatives verified.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('smooth', type=Path)
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--controls', type=Path, nargs=2, metavar=('PEPC_PDB', 'PGK_CIF'))
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    target = args.out.resolve()
    target.mkdir(exist_ok=args.available or args.resume)
    if args.controls:
        registry = pd.read_table(Path(__file__).with_name('development_geometry.tsv')).set_index('gene')
        genes = dict(zip(['PEPC', 'PGK'], [f.resolve() for f in args.controls], strict=True))
    else:
        registry = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv').set_index('gene')
        genes = dict.fromkeys(registry.index[registry.status == 'included'])
    for gene, path in genes.items():
        earlier = args.smooth.resolve() / (gene + '.tsv')
        if args.available and not earlier.is_file():
            continue
        if not (target / (gene + '.tsv')).exists():
            run(args.fits.resolve() / gene, earlier, target, registry, path)
