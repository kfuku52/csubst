"""Reconstruct the same alignments under one and four rates with matched pair and site estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import scipy

from apply_pairs import SOURCE, apply_pairs, frozen_pairs
from adaptive import DIRECTIONS, METHODS, Strength
from apply_adaptive import Predictions
from compose import BASES, COLUMNS, HERE, Fold, site_features
from refit_sites import FIRST, MODEL, audit, identity, study_inputs
from known_rates import scaffold
from calibration import calibrate, features, parent_distance
from conditional import contrasts, geometry
from coupling import allocation_gain
from fit_panel import focal_hash, refit
from generator import sim, simulate
from holdouts import arguments

N = 16
FITS = {'four': MODEL + '+R4', 'single': MODEL}
ARMS = ['rates', 'contact', 'drift', 'signal']
PILOTS = {'single': {'PEPC': 95001, 'PGK': 105001}, 'four': {'PEPC': 93601, 'PGK': 103601}}
PROFILES = ('raw', 'global')
FIXED = [s + name for s in ['', 'pair_'] for name in DIRECTIONS]


def adjusted(profile):
    if profile == 'global':
        return [*FIXED, *METHODS]
    if profile == 'raw':
        return ['raw_' + method for method in FIXED]
    raise ValueError(profile)


def design(sc, coords, pairs, test, parent):
    g = features(parent, pairs, sc.edges)['global']
    tv, valid = parent_distance(parent, pairs)
    field = contrasts(tv, valid, coords)
    mean, count = field.training(~test)
    packing = -geometry(coords)[0]
    mapped = np.isfinite(coords).all(axis=1)
    control = packing.copy()
    control[mapped] = np.random.default_rng(5083).permutation(packing[mapped])
    x = site_features(tv, valid, ~test, mean, count > 0, packing, control)
    mask = field.support & (count > 0)
    return g, mask, Fold(np.flatnonzero(test), x, mask[test])


def predict(out, y, profiles, test, g, mask, fold):
    weights = frozen_pairs()
    table = pd.read_table(HERE / 'weights.tsv', converters={k: float for k in COLUMNS})
    study = Predictions('unseen', 'replication', table)
    for label, profile in profiles.items():
        prefix = label + '/'
        fit = calibrate(y[~test], profile[~test], [g[~test]])
        ref = profile * fit.factors([g])
        b, a = profile[test], ref[test]
        study.collect(label, (0, 0), fold, y[~test], ref[~test], mask[~test], a, y[test])
        rows, = study.rows[label]
        out[prefix + 'slope'] = fit.beta[0]
        out[prefix + 'global'] = rows[label].to_numpy()
        for method in [*DIRECTIONS, *METHODS]:
            name = label + ':' + method
            out[prefix + method] = rows[name].to_numpy()
            out[prefix + 'allocation/' + method] = rows[name + ':allocation'].sum(skipna=False)
        for info in study.strengths:
            if info['baseline'] == label:
                out[prefix + 'strengths/' + info['model']] = np.array([info['t'], info['u']])
        for method in DIRECTIONS:
            z = fold.x @ study.parameters[label][method]
            raw, _ = Strength(1., 1.).apply(b, z, fold.active)
            out[prefix + 'raw_' + method] = raw.sum(axis=1)
            out[prefix + 'allocation/raw_' + method] = allocation_gain(y[test], b, raw).sum()
        for suffix, base in [('', a), ('raw_', b)]:
            x, pairs = apply_pairs(base, fold.active, fold.x, weights[label])
            out[prefix + suffix + 'features'] = x
            for method, totals in pairs.items():
                out[prefix + suffix + 'pair_' + method] = totals
    return out


def calculate(sc, coords, root, seed):
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', sc.tree, report)
    args[args.index('--random_seed') + 1] = str(seed)
    with TemporaryDirectory() as tmp, chdir(tmp), (Path(tmp) / 'projection.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        pairs, test, y, parent, profiles, out = study_inputs(sc, args, root)
        return predict(out, y, profiles, test, *design(sc, coords, pairs, test, parent))


def verify(data):
    audit(data)
    for label in BASES:
        for profile in PROFILES:
            start = data[label] if profile == 'raw' else data[label + '/global']
            for key in adjusted(profile):
                values = data[label + '/' + key]
                if not np.isfinite(values).all() or np.any(values < 0.):
                    raise ValueError('Invalid predicted expectation.')
                np.testing.assert_array_equal(values > 0., start > 0.)
                np.testing.assert_allclose(values.sum(), start.sum(), rtol=1.e-12, atol=1.e-13)


def validate(data, source, fit, arm, seed):
    if ((str(data['source']), str(data['fit']), str(data['arm']), int(data['seed']))
            != (source, fit, arm, seed)):
        raise ValueError('Incompatible reconstruction record.')
    verify(data)


def digest():
    value = hashlib.sha256(identity().encode())
    for name in ['apply_pairs.py', 'traits.py', 'learn_traits.py', 'evaluate_traits.py', 'matched_refits.py',
                 'weights.tsv']:
        value.update(hashlib.sha256(SOURCE.with_name(name).read_bytes()).digest())
    return value.hexdigest()


def settings():
    return dict(first=FIRST, seeds=N, fits=FITS, arms=ARMS, source=digest(), python=platform.python_version(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                iqtree=subprocess.check_output(['iqtree', '--version'], text=True).splitlines()[0])


def pilot(sc, coords, name, roots):
    from refit_sites import calculate as earlier
    for fit, root in zip(['single', 'four'], roots, strict=True):
        seed = PILOTS[fit][name]
        for arm in (['drift', 'signal'] if fit == 'single' else ['rates', 'contact']):
            folder, = (root / name).glob(f'fit-{seed}-{arm}.*')
            before = earlier(sc, coords, folder, seed)
            after = calculate(sc, coords, folder, seed)
            verify(after)
            for key in before:
                np.testing.assert_allclose(after[key], before[key], rtol=1.e-12, atol=1.e-14)
            print(name, fit, arm, 'verified', len(before), 'shared arrays', flush=True)


def initialize(sc, coords):
    global STUDY
    STUDY = (sc, coords)


def run_one(directory, source, fit, arm, seed):
    sc, coords = STUDY
    tag = f'{fit}-{seed}-{arm}'
    output = directory / (tag + '.npz')
    if output.exists():
        with np.load(output, allow_pickle=False) as record:
            data = {k: record[k] for k in record}
        validate(data, source, fit, arm, seed)
        np.testing.assert_array_equal(data['truth'], sc.truth[arm][data['keep']])
        return tag, str(data['focal']), str(data['alignment']), 0.
    then = monotonic()
    tips, actual = simulate(sc, arm, seed)
    focal = focal_hash(sc, tips)
    with TemporaryDirectory(dir=directory, prefix=tag + '.') as tmp:
        root = Path(tmp)
        fasta = root / 'tips.fa'
        sim.write_fasta({name: ''.join(sc.codons[tips[i]]) for i, name in sc.tips.items()}, fasta)
        alignment = hashlib.sha256(fasta.read_bytes()).hexdigest()
        try:
            refit(root, sc, seed, FITS[fit])
            data = calculate(sc, coords, root, seed)
            verify(data)
            if hashlib.sha256(fasta.read_bytes()).hexdigest() != alignment:
                raise ValueError('Input changed.')
            keep = data['keep']
            np.savez_compressed(root / 'done.npz', seed=seed, arm=arm, fit=fit, source=source, focal=focal,
                                alignment=alignment, truth=sc.truth[arm][keep], actual=actual[keep], **data)
        except Exception:
            shutil.copytree(root, directory / ('failure-' + root.name))
            raise
        (root / 'done.npz').replace(output)
    return tag, focal, alignment, monotonic() - then


def run(args):
    out = args.out.resolve()
    config = settings()
    out.mkdir(exist_ok=args.resume)
    path = out / 'panel.json'
    if args.resume:
        if json.loads(path.read_text()) != config:
            raise ValueError('Unexpected settings on resume.')
    else:
        path.write_text(json.dumps(config, indent=2) + '\n')
    with TemporaryDirectory() as tmp:
        for name, path in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            sc, coords = scaffold(Path(tmp), name, path.resolve())
            if args.pilot:
                pilot(sc, coords, name, [p.resolve() for p in args.pilot])
                continue
            directory = out / name
            directory.mkdir(exist_ok=args.resume)
            seeds = range(FIRST[name], FIRST[name] + N)
            focal, alignments = {}, {}
            with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(sc, coords)) as pool:
                jobs = {pool.submit(run_one, directory, config['source'], fit, arm, seed): (fit, arm, seed)
                        for fit in FITS for seed in seeds for arm in ARMS}
                for i, item in enumerate(as_completed(jobs), 1):
                    label, focal[jobs[item]], alignments[jobs[item]], elapsed = item.result()
                    print(name, i, '/', len(jobs), label, f'{elapsed:.2f}s', flush=True)
            for seed in seeds:
                for fit in FITS:
                    if focal[fit, 'signal', seed] != focal[fit, 'drift', seed]:
                        raise ValueError('Focal sequences changed under the paired shift.')
                for arm in ARMS:
                    if alignments['single', arm, seed] != alignments['four', arm, seed]:
                        raise ValueError('Different alignments across fitted models.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['pepc', 'pgk', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--pilot', nargs=2, metavar=('SINGLE', 'FOUR'), type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
