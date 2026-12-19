"""Reconstruct matched pair proposals and all-position location scores on the same folds."""
import argparse
from contextlib import chdir, redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from fit_varying import (BASES, COMP, HERE, KEY, NAMES, PANELS, calibrate, coordinates, counts,
                         fingerprint, parent_distance, partitions, sample, structural)
from all_sites import features
from apply_pairs import SOURCE, apply_pairs, frozen_pairs
from compose import site_features
from conditional import contrasts
from conditional_sites import allocate
from predict_shrinkage import weights_for

TERMS = ['VA', 'VAP', 'VAS']
CANDIDATES = ['contact', 'global', *TERMS]
COLUMNS = ['dist_bl', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS']


def version():
    files = [Path(__file__), HERE / 'fit_varying.py', SOURCE, SOURCE.with_name('apply_pairs.py'),
             COMP / 'all_weights.tsv', COMP / 'conditional_sites.py', COMP / 'compose.py', COMP / 'all_sites.py',
             HERE.parent / 'ancestral_neighborhood/calibration.py']
    return fingerprint(files)


def collect(root, panel, coords):
    cb, y, primary, parent = counts(root)
    pairs = cb[KEY].to_numpy()
    tv, valid = parent_distance(parent, pairs)
    xyz = coordinates(root, coords, y.shape[1])
    mapping = structural(xyz)
    field = contrasts(tv, valid, xyz)
    maps = features(parent, pairs, pd.read_table(root / 'contacts.tsv'))
    site = weights_for(root.name, panel)
    direct = frozen_pairs(root.name if panel in ['enzymes', 'taxa'] else None)
    seen, group = np.zeros(len(cb), dtype=int), np.full(len(cb), -1, dtype=int)
    out = {k: cb[k].to_numpy() for k in COLUMNS}
    for label, b in primary.items():
        out[label] = b.sum(axis=1)
        for k in CANDIDATES + ['site_' + term for term in TERMS]:
            out[label + '/' + k] = np.full(len(cb), np.nan)
    np.testing.assert_allclose(y.sum(axis=1), out['OCNany2spe'], rtol=1.e-9, atol=1.e-12)
    for i, (_, train, fold) in enumerate(partitions(cb, tv, valid, mapping)):
        ids = fold.ids
        group[ids] = i
        seen[ids] += 1
        means, count = field.training(train)
        x = site_features(tv, valid, train, means, count > 0, *mapping[1:])
        active = field.support[ids] & (count > 0)
        for label, b in primary.items():
            prefix = label + '/'
            for method in ['contact', 'global']:
                g = maps[method]
                fit = calibrate(y[train], b[train], [g[train]])
                profile = b[ids] * fit.factors([g[ids]])
                out[prefix + method][ids] = profile.sum(axis=1)
                if method == 'global':
                    _, totals = apply_pairs(profile, active, x, direct[label])
                    for term in TERMS:
                        out[prefix + term][ids] = totals[term]
            # Deliberately independent of the matched coverage and global decay.
            for term in TERMS:
                name = 'site_' + term
                z = fold.x[:, :len(NAMES)] @ site[label][name]
                _, change = allocate(b[ids], y[ids], fold.active, z)
                out[prefix + name][ids] = change.sum(axis=1)
    np.testing.assert_array_equal(seen, 1)
    return dict(panel=panel, dataset=root.name, pairs=pairs, group=group, **out)


def read(path, panel, gene, source):
    with np.load(path, allow_pickle=False) as record:
        data = {key: record[key] for key in record}
    if any(str(data[k]) != name for k, name in [('panel', panel), ('dataset', gene), ('source', source)]):
        raise ValueError('Unexpected input panel, gene or code version.')
    length = len(data['pairs'])
    if any(v.shape != (length,) for v in data.values() if v.ndim == 1):
        raise ValueError('Inconsistent focal subsets.')
    for label in BASES:
        for method in CANDIDATES:
            values = data[label + '/' + method]
            if not np.isfinite(values).all() or (values < 0.).any():
                raise ValueError('Nonfinite or negative N proposal.')
            np.testing.assert_array_equal(values > 0., data[label] > 0.)
    return data


def run(args):
    genes, coords = sample(args.panel)
    source = version()
    base = args.fits.resolve()
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    if args.gene and not set(args.gene) <= set(genes):
        raise ValueError('Unknown gene.')
    for gene in args.gene or genes:
        root, path = base / gene, out / (gene + '.npz')
        if not path.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                values = collect(root, args.panel, coords)
                np.savez_compressed(path.name, source=source, **values)
                Path(path.name).replace(path)
        data = read(path, args.panel, gene, source)
        print(args.panel, gene, len(data['group']), 'pairs', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=PANELS)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--gene', nargs='+')
    run(cli.parse_args())
