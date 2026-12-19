"""Compare spatial weights on opposite sides of the focal site at identical sequence offsets."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from csubst import empirical_urn as urn
from geometry import REPORTS, atoms
from transfer import GRID, KEY, calibrate, curves, features, matches, parent_distance, projections, urn_profiles

WIDTHS = (4, 8, 16)
KERNELS = [f'gauss_{w}' for w in WIDTHS] + ['hard_8'] + [f'swap_{w}' for w in WIDTHS]
BASES = ('codon', 'empirical_all')


def weights(dist):
    gaussian = np.exp(-.5 * (dist[:, None] / np.array(WIDTHS))**2)
    return np.column_stack([gaussian, dist <= 8.])


def contrasts(tv, valid, xyz):
    """The orientation control swaps the two distances, keeping both neighbors and their support."""
    if tv.shape != valid.shape or xyz.shape != (tv.shape[1], 3):
        raise ValueError('Inconsistent site axes')
    rng = np.random.default_rng(73129)
    mapped = np.isfinite(xyz).all(axis=1)
    matrix = cdist(xyz, xyz)
    divergence = np.ascontiguousarray(tv.T)
    eligible = np.ascontiguousarray(valid.T)
    result = np.zeros((len(KERNELS), tv.shape[1], tv.shape[0]))
    marginal = np.zeros(tv.shape[1], dtype=int)
    for i in np.flatnonzero(mapped):
        offset = np.arange(3, min(i + 1, tv.shape[1] - i))
        offset = offset[mapped[i - offset] & mapped[i + offset]]
        marginal[i] = len(offset)
        if not len(offset):
            continue
        left, right = i - offset, i + offset
        low, high = weights(matrix[i, left]), weights(matrix[i, right])
        delta = low - high
        flips = rng.choice([-1., 1.], size=(len(offset), 1))
        coefficient = np.column_stack([delta, flips * delta[:, :len(WIDTHS)]])
        ok = eligible[left] & eligible[right] & eligible[i]
        diff = divergence[right] - divergence[left]
        diff[~ok] = 0.
        denom = 1. + (low + high).T @ ok
        numerator = coefficient.T @ diff
        result[:, i] = numerator / np.vstack([denom, denom[:len(WIDTHS)]])
    if not np.isfinite(result).all() or np.max(np.abs(result)) > 1. + 1.e-12:
        raise ValueError('Invalid distance contrast')
    return {k: v.T for k, v in zip(KERNELS, result, strict=True)}, marginal


def coordinates(root, ref, length, path=None):
    if path is None:
        with np.load(root / 'coordinates.npz', allow_pickle=False) as data:
            sites, coords = data['sites'], data['xyz']
        digest = hashlib.sha256(sites.astype('<i4').tobytes() + coords.astype('<f4').tobytes()).hexdigest()
        check = ref.loc[root.name, 'coordinate_sha256']
    else:
        tip = 'Flaveria_australasica_Z25853' if root.name == 'PEPC' else 'Homo_sapiens_ENSG00000102144'
        size, sites, coords, _, _, contacts, verified = atoms(path, 'A', tip, root / 'tips.fa')
        assert size == length
        np.testing.assert_allclose(contacts, pd.read_table(root / 'contacts.tsv'), rtol=0., atol=5.01e-9)
        digest, check = verified['ca_sha256'], ref.loc[root.name, 'ca_sha256']
    if digest != check:
        raise ValueError(f'Unexpected coordinates for {root.name}')
    xyz = np.full((length, 3), np.nan)
    xyz[sites] = coords
    return xyz


def background(root):
    """Use standard predictions on the same clade pairs as standard.py after filtering sisters."""
    cb, y, codon, g, data, _, _ = projections(root)
    pairs = cb[KEY].to_numpy()
    use = data.parents[pairs[:, 0]] != data.parents[pairs[:, 1]]
    cb = cb[use].reset_index(drop=True)
    pairs, y = pairs[use], y[use]
    parent = data.aa_parent[data.aa_rows]
    x = features(parent, pairs, pd.read_table(root / 'contacts.tsv'))['global']
    ids = g['_asrv_training_ids']
    rate = urn._fit(data, ids).n_rate
    empirical = matches(urn_profiles(g, data, ids, rate), pairs)
    np.testing.assert_allclose(empirical.sum(axis=1), cb.ECNany2spe, rtol=1.e-9, atol=1.e-12)
    original = {'codon': codon[use], 'empirical_all': empirical}
    group = cb[['fold_a', 'fold_b']].to_numpy()
    result = {label: np.full_like(y, np.nan) for label in BASES}
    for job in np.unique(group, axis=0):
        train = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        if np.isin(pairs[train], pairs[test]).any():
            raise ValueError('Calibration touches a held-out edge.')
        for label, base in original.items():
            model = calibrate(y[train], base[train], [x[train]])
            result[label][test] = base[test] * model.factors([x[test]])
    return cb, y, result, *parent_distance(parent, pairs)


def verify(frame, standard):
    reference = pd.read_table(standard)
    keys = ['pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s', 'q1', 'q2', 'q3', 'q4']
    for subset, check in [('all', 'non_sister'), ('terminal', 'terminal_non_sister')]:
        for label in BASES:
            one = frame[(frame.baseline == label) & (frame.subset == subset) & (frame.gamma == 0.)]
            other = reference[(reference.baseline == label) & (reference.subset == check) &
                              (reference.model == 'decay_global')]
            assert len(one) == len(KERNELS) and len(other) == 1
            np.testing.assert_allclose(one[keys].to_numpy(), np.tile(other[keys].to_numpy(), (len(one), 1)),
                                       rtol=1.e-9, atol=1.e-12)


def calculate(root, ref, standard, out, path=None):
    with TemporaryDirectory(dir=out) as temp, chdir(temp), (out / (root.name + '.log')).open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        cb, y, predictions, tv, valid = background(root)
        xyz = coordinates(root, ref, y.shape[1], path)
        effect, marginal = contrasts(tv, valid, xyz)
        frame = pd.DataFrame(curves(cb, y, predictions, effect))
        frame.insert(0, 'dataset', root.name)
        verify(frame, standard)
        frame['mapped'] = np.isfinite(xyz).all(axis=1).sum()
        frame['supported'] = (marginal > 0).sum()
        frame['offsets'] = marginal.sum()
        dest = Path(root.name + '.tsv')
        frame.to_csv(dest, sep='\t', index=False, na_rep='NA', float_format='%.17g')
        dest.replace(out / dest)
    print(root.name, len(cb), 'pairs,', marginal.sum(), 'matched offsets', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('standard', type=Path)
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--controls', type=Path, nargs=2, metavar=('PEPC_PDB', 'PGK_CIF'))
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=args.available or args.resume)
    if args.controls:
        ref = pd.read_table(Path(__file__).with_name('development_geometry.tsv')).set_index('gene')
        inputs = dict(zip(['PEPC', 'PGK'], [f.resolve() for f in args.controls], strict=True))
    else:
        ref = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv').set_index('gene')
        inputs = dict.fromkeys(ref.index[ref.status == 'included'])
    for gene, coords in inputs.items():
        source = args.fits.resolve() / gene
        standard = args.standard.resolve() / (gene + '.tsv')
        if args.available and not standard.is_file():
            continue
        dest = out / (gene + '.tsv')
        if not dest.is_file():
            calculate(source, ref, standard, out, coords)
        if len(pd.read_table(dest)) != len(BASES) * len(KERNELS) * len(GRID) * 2:
            raise ValueError(f'Incomplete curves in {dest}')


if __name__ == '__main__':
    main()
