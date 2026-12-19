"""Construct global, site and pair predictors without conditioning coverage on a structure."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compose import BASES, COLUMNS, Fold, compress, percentile, registry, site_features
from calibration import calibrate, features, parent_distance
from conditional import coordinates, geometry
from holdouts import KEY, arguments, blocks, load, matches, urn_profiles
from unrounded import codon_projections, projections

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_pair_traits'))
from traits import NAMES, expected
from learn_traits import block


def divergence(tv, valid):
    """Exclude the focal position from each valid pair's sequence average."""
    if tv.ndim != 2 or tv.shape != valid.shape or valid.dtype != bool or not np.isfinite(tv[valid]).all():
        raise ValueError('Expected a matrix with finite parental differences at supported sites.')
    total = np.where(valid, tv, 0.)
    n = valid.sum(axis=1, keepdims=True) - valid
    return np.divide(total.sum(axis=1, keepdims=True) - total, n, where=valid & (n > 0),
                     out=np.full_like(total, -1., dtype=float))


def structural(xyz):
    if xyz is None:
        return None
    mapped = np.isfinite(xyz).all(axis=1)
    packing = -geometry(xyz)[0]
    shuffle = packing.copy()
    shuffle[mapped] = np.random.default_rng(5083).permutation(packing[mapped])
    return mapped, packing, shuffle


def unmasked_fold(tv, valid, train, test, mapping=None):
    if (train & test).any():
        raise ValueError('The training and test sets overlap.')
    present = valid[train].any(axis=0)
    zero = np.zeros(valid.shape[1])
    # Reuse the exact V and A calculations. The two mirrored columns
    # and the placeholder packing columns are identically zero.
    x = site_features(tv, valid, train, np.zeros((2, len(zero))), present, zero, zero)
    if mapping is not None:
        mapped, packing, shuffle = mapping
        x[:, 2] = percentile(packing, present & mapped)
        x[:, 3] = percentile(shuffle, present & mapped)
    return Fold(np.flatnonzero(test), x, valid[test] & present)


def counts(root):
    """Project both baselines and both observations once, before decimal output."""
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', root / 'tree.nwk', report)
    args[args.index('--random_seed') + 1] = (root / 'complete').read_text().split()[1]
    args.extend(['--max_arity', '3'])
    codon = codon_projections(args)
    g, info, rates, n = load(args)
    ids = g['_asrv_training_ids']
    assignments = blocks(g['tree'], ids, len(n))
    cb = pd.read_table(root / 'counts.tsv')
    a, b = cb[KEY].to_numpy().T
    keep = np.isin(a, ids) & np.isin(b, ids) & (assignments[a] >= 0) & (assignments[b] >= 0)
    keep &= info.parents[a] != info.parents[b]
    cb = cb[keep].reset_index(drop=True)
    pairs = cb[KEY].to_numpy()
    if cb.duplicated(KEY).any():
        raise ValueError('Duplicate input pair.')
    cb[['fold_a', 'fold_b']] = np.sort(assignments[pairs], axis=1)
    projected, y, by_codon = projections(g, n, pairs, *codon)
    for key, new in projected.items():
        np.testing.assert_allclose(cb[key], new, rtol=1.e-9, atol=1.e-12)
    by_urn = urn_profiles(g, info, ids, rates.n_rate)
    primary = dict(codon=matches(by_codon, pairs), empirical_all=matches(by_urn, pairs))
    for key, column in [('codon', 'codon'), ('empirical_all', 'ECNany2spe')]:
        np.testing.assert_allclose(primary[key].sum(axis=1), projected[column], rtol=1.e-9, atol=1.e-12)
    return cb.assign(**projected), y, primary, info.aa_parent[info.aa_rows]


def prepare(root, coords, *, matched=False):
    cb, y, primary, parent = counts(root)
    pairs = cb[KEY].to_numpy()
    tv, valid = parent_distance(parent, pairs)
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    extra = {}
    if matched:
        gm = features(parent, pairs, pd.read_table(root / 'contacts.tsv'))['global']
        np.testing.assert_array_equal(g[gm >= 0.], gm[gm >= 0.])
        extra = {key: np.empty_like(y) for key in BASES}
    jobs = cb[['fold_a', 'fold_b']].to_numpy()
    profiles = {key: np.empty_like(y) for key in BASES}
    folds = []
    for job in np.unique(jobs, axis=0):
        train = ~np.isin(jobs, job).any(axis=1)
        test = (jobs == job).all(axis=1)
        if not train.any() or np.isin(pairs[train], pairs[test]).any():
            raise ValueError('Invalid branch partition.')
        f = unmasked_fold(tv, valid, train, test, mapping)
        plain = unmasked_fold(tv, valid, train, test)
        np.testing.assert_array_equal(plain.active, f.active)
        np.testing.assert_array_equal(plain.x[:, :2], f.x[:, :2])
        folds.append(f)
        for key, b in primary.items():
            fit = calibrate(y[train], b[train], [g[train]])
            profiles[key][test] = b[test] * fit.factors([g[test]])
            if matched:
                previous = calibrate(y[train], b[train], [gm[train]])
                extra[key][test] = b[test] * previous.factors([gm[test]])
    np.testing.assert_array_equal(np.sort(np.concatenate([f.ids for f in folds])), np.arange(len(cb)))
    return cb, y, primary, profiles, folds, extra


def reduce_training(y, profiles, folds):
    output = compress(y, profiles, folds)
    groups = np.full(len(y), -1)
    for i, f in enumerate(folds):
        groups[f.ids] = i
    for key, values in profiles.items():
        x = np.zeros((len(groups), len(NAMES)))
        for f in folds:
            x[f.ids] = expected(values[f.ids], f.active, f.x[:, :len(NAMES)])
        packed = block(dict(group=groups, OCNany2spe=y.sum(axis=1),
                            **{key: values.sum(axis=1), key + '_x': x}), key)
        for name, array in packed.items():
            output['direct_' + key + '_' + name] = array
    return output


def training(fits, out, resume):
    genes, coords = registry('enzymes')
    out.mkdir(exist_ok=resume)
    for gene in genes:
        path = out / (gene + '.npz')
        if path.exists():
            with np.load(path, allow_pickle=False) as row:
                if str(row['gene']) != gene or row['columns'].tolist() != COLUMNS:
                    raise ValueError('Wrong gene or columns.')
            continue
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            cb, y, _, profiles, folds, _ = prepare(fits / gene, coords)
            arrays = reduce_training(y, profiles, folds)
            np.savez_compressed(Path(tmp) / path.name, gene=gene, columns=COLUMNS, **arrays)
            (Path(tmp) / path.name).replace(path)
        print(gene, len(cb), 'pairs across', len(folds), 'folds', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--resume', action='store_true')
    options = cli.parse_args()
    training(options.fits.resolve(), options.out.resolve(), options.resume)
