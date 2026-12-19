"""Fit the parental class comparisons on the exact splits used for the distance trends."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from distance_inputs import BASES, COHORTS, KEY, load, reference, signature
from fit_varying import HERE, counts, fingerprint
from parent_classes import DAYHOFF, MODELS, ORDER, SCRAMBLED, SWAPS, predict, predictors
from coupling import allocation_gain


def version():
    files = [Path(__file__), HERE / 'parent_classes.py', HERE.parent / 'ancestral_neighborhood/calibration.py',
             HERE.parent / 'ancestral_coupling/coupling.py']
    code = fingerprint(files) + signature() + repr((ORDER, DAYHOFF, tuple(SCRAMBLED.tolist())))
    return hashlib.sha256(code.encode()).hexdigest()


def rebuild(root, expected):
    cb, obs, primary, parent = counts(root)
    pairs = cb[KEY].to_numpy()
    np.testing.assert_array_equal(pairs, expected['pairs'])
    np.testing.assert_array_equal(obs.sum(axis=1), expected['OCNany2spe'])
    maps = predictors(parent, pairs, pd.read_table(root / 'contacts.tsv'))
    folds = cb[['fold_a', 'fold_b']].to_numpy()
    jobs, group = np.unique(folds, axis=0, return_inverse=True)
    group = group.ravel()
    np.testing.assert_array_equal(group, expected['group'])
    result = {}
    for label, base in primary.items():
        total = np.full((len(MODELS), len(obs)), np.nan)
        position = np.full_like(total, np.nan)
        slopes = np.full((len(MODELS), len(jobs), 2), np.nan)
        total[0], position[0], slopes[0] = base.sum(axis=1), 0., 0.
        for i, job in enumerate(jobs):
            train, test = ~np.isin(folds, job).any(axis=1), group == i
            if np.isin(pairs[train], pairs[test]).any():
                raise ValueError('Shared branch in background and focal predictions.')
            for name, fitted, strength, local in predict(obs, base, maps, train, test):
                k = MODELS.index(name)
                total[k, test] = fitted.sum(axis=1)
                position[k, test] = allocation_gain(obs[test], base[test], fitted)
                slopes[k, i] = strength, local
        result[label] = total
        result[label + '/location'] = position
        result[label + '/slopes'] = slopes
    return result


def read(path, expected, panel, gene, source):
    with np.load(path, allow_pickle=False) as z:
        if (str(z['version']), str(z['panel']), str(z['gene']), z['models'].tolist()) != (source, panel, gene, MODELS):
            raise ValueError('Incompatible class predictions.')
        data = {k: z[k] for k in z.files if k not in ['version', 'panel', 'gene', 'models']}
    for label in BASES:
        total, allocation, slopes = [data[label + key] for key in ['', '/location', '/slopes']]
        if (total.shape != (len(MODELS), len(expected['group'])) or allocation.shape != total.shape
                or not np.isfinite(total).all() or np.isinf(allocation).any() or (total < 0.).any()
                or not ((total > 0.) == (total[0] > 0.)).all()):
            raise ValueError('Invalid pair predictions.')
        if (slopes.shape != (len(MODELS), 15, 2) or not np.isfinite(slopes).all()
                or (slopes < 0.).any() or (slopes > np.log(100.) + 1.e-12).any()
                or (slopes[:, :, 1] > slopes[:, :, 0]).any()):
            raise ValueError('Invalid fitted slopes.')
        for name in ['raw', 'global', 'contact']:
            np.testing.assert_allclose(total[MODELS.index(name)], expected[label + '/' + name],
                                       rtol=1.e-10, atol=1.e-13)
        for name, (control, _) in SWAPS.items():
            k, ref = MODELS.index(name), MODELS.index(control)
            np.testing.assert_array_equal(slopes[k, :, 0], slopes[ref, :, 0])
            keep = slopes[k, expected['group'], 1] == 0.
            for values in [total, allocation]:
                np.testing.assert_array_equal(values[k, keep], values[ref, keep])
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=COHORTS)
    cli.add_argument('fits', type=Path)
    cli.add_argument('distances', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--genes', nargs='+')
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    old, _ = reference(args.panel)
    genes = sorted(old.dataset.unique())
    if args.genes:
        if not set(args.genes).issubset(genes) or len(set(args.genes)) != len(args.genes):
            cli.error('Unknown or repeated gene in this panel.')
        genes = args.genes
    source, earlier = version(), signature()
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    for gene in genes:
        path = out / (gene + '.npz')
        expected = load(args.distances / path.name, args.panel, gene, earlier, old)
        if not path.exists():
            root = args.fits.resolve() / gene
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), path.with_suffix('.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                result = rebuild(root, expected)
                temp = Path(tmp) / path.name
                np.savez_compressed(temp, panel=args.panel, gene=gene, version=source, models=MODELS, **result)
                read(temp, expected, args.panel, gene, source)
                temp.replace(path)
        read(path, expected, args.panel, gene, source)
        print(args.panel, gene, len(expected['group']), 'pairs verified', flush=True)


if __name__ == '__main__':
    main()
