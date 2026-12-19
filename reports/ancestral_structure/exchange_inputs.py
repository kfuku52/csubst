"""Rebuild the matched neighborhood proposals for partner exchange scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from margin_inputs import (BASES, COMP, KEY, PANELS, calibrate, counts, features, fingerprint, read, sample,
                           version)
from shrink_refits import (ARMS, FIRST, FITS, N, arguments, focal_hash, refit, reuse, scaffold, settings,
                           sim, simulate, study_inputs, validate)

NEIGHBORS = ('contact', 'sequence', 'shuffle')


def signature():
    code = fingerprint([Path(__file__), COMP / 'shrink_refits.py', COMP / 'refit_sites.py'])
    return hashlib.sha256((version() + code).encode()).hexdigest()


def predict(pairs, parent, edges, y, primary, folds, stored, *, check_contact):
    maps = features(parent, pairs, edges)
    out = {label + '/' + k: np.full(len(stored['pairs']), np.nan) for label in BASES for k in NEIGHBORS}
    for test, train, target in folds:
        if np.isin(pairs[test], pairs[train]).any() or not train.any():
            raise ValueError('Invalid clade split.')
        np.testing.assert_array_equal(pairs[test], stored['pairs'][target])
        for label, b in primary.items():
            for key in ['global', *NEIGHBORS]:
                x = maps[key]
                estimator = calibrate(y[train], b[train], [x[train]])
                proposal = (b[test] * estimator.factors([x[test]])).sum(axis=1)
                column = label + '/' + key
                if key == 'global' or (key == 'contact' and check_contact):
                    np.testing.assert_allclose(proposal, stored[column][target], rtol=1.e-11, atol=1.e-14)
                if key in NEIGHBORS:
                    out[column][target] = proposal
    for key, value in out.items():
        if not np.isfinite(value).all() or (value < 0.).any():
            raise ValueError('Incomplete or negative projection.')
        np.testing.assert_array_equal(value > 0., stored[key.split('/')[0]] > 0.)
    return out


def attach(path, source, expected, stored):
    with np.load(path, allow_pickle=False) as raw:
        if any(str(raw[k]) != v for k, v in dict(source=source, **expected).items()):
            raise ValueError('Changed projection inputs.')
        if set(raw.files) != set(expected) | {'source', 'pairs'} | {b + '/' + k for b in BASES for k in NEIGHBORS}:
            raise ValueError('Missing projection arrays.')
        np.testing.assert_array_equal(raw['pairs'], stored['pairs'])
        for label in BASES:
            for key in NEIGHBORS:
                column = label + '/' + key
                value = raw[column]
                if not np.isfinite(value).all() or (value < 0.).any():
                    raise ValueError('Invalid expectations.')
                np.testing.assert_array_equal(value > 0., stored[label] > 0.)
                if column in stored:
                    np.testing.assert_array_equal(stored[column], value)
                stored[column] = value
    return stored


def empirical(args):
    source, original = signature(), version()
    genes, _ = sample(args.panel)
    out, fits = args.out.resolve(), args.fits.resolve()
    out.mkdir(exist_ok=args.resume)
    for gene in genes:
        details = dict(panel=args.panel, dataset=gene)
        stored = read(args.margins / (gene + '.npz'), args.panel, gene, original)
        path = out / (gene + '.npz')
        if not path.exists():
            root = fits / gene
            with TemporaryDirectory(dir=out) as temp, chdir(temp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                cb, y, primary, parent = counts(root)
                pairs = cb[KEY].to_numpy()
                groups = cb[['fold_a', 'fold_b']].to_numpy()
                folds = []
                for i, job in enumerate(np.unique(groups, axis=0)):
                    train = ~np.isin(groups, job).any(axis=1)
                    test = (groups == job).all(axis=1)
                    np.testing.assert_array_equal(test, stored['group'] == i)
                    folds.append((test, train, test))
                predictions = predict(pairs, parent, pd.read_table(root / 'contacts.tsv'), y, primary,
                                      folds, stored, check_contact=True)
                np.savez_compressed(path.name, source=source, pairs=pairs, **details, **predictions)
                Path(path.name).replace(path)
        attach(path, source, details, stored)
        print(args.panel, gene, len(stored['pairs']), 'matched pairs', flush=True)


def initialize(sc):
    global SCAFFOLD
    SCAFFOLD = sc


def replay(path, result, archive, label, code, source, fit, seed, arm):
    sc = SCAFFOLD
    with np.load(path, allow_pickle=False) as z:
        stored = {k: z[k] for k in z}
    validate(stored, code, fit, arm, seed)
    details = dict(dataset=label, alignment=str(stored['alignment']), tag=path.stem)
    mode = 'verified'
    if not result.exists():
        tips, actual = simulate(sc, arm, seed)
        np.testing.assert_array_equal(actual[stored['keep']], stored['actual'])
        np.testing.assert_array_equal(sc.truth[arm][stored['keep']], stored['truth'])
        if focal_hash(sc, tips) != str(stored['focal']):
            raise ValueError('Changed focal sample.')
        with TemporaryDirectory(dir=result.parent) as tmp:
            root = Path(tmp).resolve()
            fasta = root / 'tips.fa'
            sim.write_fasta({v: ''.join(sc.codons[tips[k]]) for k, v in sc.tips.items()}, fasta)
            if hashlib.sha256(fasta.read_bytes()).hexdigest() != details['alignment']:
                raise ValueError('Different reconstruction alignment.')
            if archive is not None and archive.is_file():
                reuse(archive, root)
                mode = 'cached'
            else:
                refit(root, sc, seed, FITS[fit])
                mode = 'refit'
            report, = (root / 'iqtree').glob('*.iqtree')
            model, = [v.split(':', 1)[1].strip() for v in report.read_text().splitlines()
                      if v.startswith('Model of substitution:')]
            if model != FITS[fit]:
                raise ValueError('Different rate model.')
            options = arguments(fasta, sc.tree, report)
            options[options.index('--random_seed') + 1] = str(seed)
            (root / 'projection').mkdir()
            with chdir(root / 'projection'), (root / 'check.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                pairs, test, y, parent, primary, initial = study_inputs(sc, options, root)
            for key, array in initial.items():
                if array.dtype.kind == 'f':
                    np.testing.assert_allclose(array, stored[key], rtol=1.e-9, atol=1.e-12)
                else:
                    np.testing.assert_array_equal(array, stored[key])
            estimates = predict(pairs, parent, sc.edges, y, primary, [(test, ~test, slice(None))],
                                stored, check_contact=False)
            np.savez_compressed(root / result.name, source=source, pairs=pairs[test], **details, **estimates)
            (root / result.name).replace(result)
    attach(result, source, details, stored)
    return path.stem, mode


def simulated(args):
    config = settings()
    source = signature()
    if config != json.loads((args.matched / 'panel.json').read_text()):
        raise ValueError('Mismatched reconstruction settings.')
    output = args.out.resolve()
    output.mkdir(exist_ok=args.resume)
    with TemporaryDirectory() as tmp:
        for label, geometry in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            out = output / label
            out.mkdir(exist_ok=args.resume)
            tasks = []
            for fit in FITS:
                for seed in range(FIRST[label], FIRST[label] + N):
                    for arm in ARMS:
                        tag = f'{fit}-{seed}-{arm}'
                        path = args.matched / label / (tag + '.npz')
                        if args.available and not path.is_file():
                            continue
                        archive = None if args.cache is None else args.cache / (label + '-' + tag + '.zip')
                        tasks.append((path, out / path.name, archive, label, config['source'], source, fit, seed, arm))
            if not tasks:
                continue
            sc, _ = scaffold(Path(tmp), label, geometry.resolve())
            with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(sc,)) as pool:
                jobs = [pool.submit(replay, *task) for task in tasks]
                for i, item in enumerate(as_completed(jobs), 1):
                    print(label, i, '/', len(jobs), *item.result(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    data = commands.add_parser('empirical')
    data.add_argument('panel', choices=PANELS)
    data.add_argument('fits', type=Path)
    data.add_argument('margins', type=Path)
    sim_args = commands.add_parser('simulated')
    for arg in ['pepc', 'pgk', 'matched']:
        sim_args.add_argument(arg, type=Path)
    sim_args.add_argument('--cache', type=Path)
    sim_args.add_argument('--jobs', type=int, default=1)
    sim_args.add_argument('--available', action='store_true')
    for command in [data, sim_args]:
        command.add_argument('out', type=Path)
        command.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    (empirical if args.mode == 'empirical' else simulated)(args)
