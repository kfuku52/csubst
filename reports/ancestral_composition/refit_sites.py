"""Reconstruct frozen and adaptive site effects on paired, independently simulated tips."""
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

from csubst import ete
from adaptive import DIRECTIONS, METHODS
from apply_adaptive import Predictions
from compose import BASES, COLUMNS, HERE, Fold, site_features
from known_rates import scaffold
from calibration import calibrate, features, parent_distance
from conditional import contrasts, geometry
from fit_panel import fingerprint, focal_hash, refit
from generator import sim, simulate
from holdouts import arguments, load, matches, urn_profiles
from prediction import counts
from unrounded import checked_reference, codon_projections, projections

MODEL = 'ECMK07+F'
FIRST = {'PEPC': 810001, 'PGK': 820001}
PILOT = {'PEPC': 95001, 'PGK': 105001}
ARMS = ['flat', 'rates', 'contact', 'random', 'drift', 'signal']
ESTIMATORS = ['raw', 'global', *DIRECTIONS, *METHODS]


def study_inputs(sc, args, root):
    options = [*args, '--max_arity', '3']
    projected = codon_projections(options)
    g, info, pooled, n = load(options)
    tips = {int(ete.get_prop(t, 'numerical_label')): t.name for t in ete.iter_leaves(g['tree'])}
    if tips != sc.tips or not np.isin(sc.pairs, g['_asrv_training_ids']).all():
        raise ValueError('Unexpected leaf labels or training exclusions.')
    original = counts(root, sc.pairs)
    cells, y, codon = projections(g, n, sc.pairs, *projected)
    observed, _ = checked_reference(original, cells)
    empirical = urn_profiles(g, info, g['_asrv_training_ids'], pooled.n_rate)
    a, b = sc.pairs.T
    ok = info.parents[a] != info.parents[b]
    parents = {i: p for i, p, _ in sc.nodes}
    np.testing.assert_array_equal(ok, [parents[u] != parents[v] for u, v in sc.pairs])
    pairs = sc.pairs[ok]
    test = sc.test[ok]
    if np.isin(pairs[test], pairs[~test]).any():
        raise ValueError('Training and focal pairs intersect.')
    profiles = dict(codon=matches(codon, pairs), empirical_all=matches(empirical, pairs))
    for key in BASES:
        np.testing.assert_allclose(profiles[key].sum(axis=1), observed[key][ok], rtol=1.e-9, atol=1.e-12)
    outcome = {k: v[ok & sc.test] for k, v in observed.items()}
    outcome.update(pairs=pairs[test], keep=ok[sc.test])
    return pairs, test, y[ok], info.aa_parent[info.aa_rows], profiles, outcome


def predict(sc, coords, args, root):
    pairs, test, y, parent, profiles, out = study_inputs(sc, args, root)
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
    fold = Fold(np.flatnonzero(test), x, mask[test])
    table = pd.read_table(HERE / 'weights.tsv', converters={c: float for c in COLUMNS})
    study = Predictions('unseen', 'replication', table)
    for label, base in profiles.items():
        fit = calibrate(y[~test], base[~test], [g[~test]])
        ref = base * fit.factors([g])
        study.collect(label, (0, 0), fold, y[~test], ref[~test], mask[~test], ref[test], y[test])
        rows, = study.rows[label]
        out[label + '/slope'] = fit.beta[0]
        out[label + '/global'] = rows[label].to_numpy()
        for method in ESTIMATORS[2:]:
            name = label + ':' + method
            out[label + '/' + method] = rows[name].to_numpy()
            out[label + '/allocation/' + method] = rows[name + ':allocation'].sum(skipna=False)
        for info in study.strengths:
            if info['baseline'] == label:
                out[label + '/strengths/' + info['model']] = np.array([info['t'], info['u']])
    return out


def calculate(sc, coords, root, seed):
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', sc.tree, report)
    args[args.index('--random_seed')+1] = str(seed)
    with TemporaryDirectory() as tmp, chdir(tmp), (Path(tmp) / 'projection.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        return predict(sc, coords, args, root)


def audit(values):
    for label in BASES:
        mass = values[label + '/global'].sum()
        for method in ESTIMATORS[2:]:
            row = values[label + '/' + method]
            if not np.isfinite(row).all() or (row < 0.).any():
                raise ValueError('Invalid focal expectation.')
            np.testing.assert_allclose(row.sum(), mass, rtol=1.e-12, atol=1.e-13)
        for key in DIRECTIONS:
            t, u = values[label + '/strengths/' + key]
            if not (0. <= t <= 1. and 0. <= u <= 1.):
                raise ValueError('Invalid strength.')
            if u == 0.:
                np.testing.assert_allclose(values[label + '/split_' + key], values[label + '/global'],
                                           rtol=1.e-12, atol=1.e-14)


def replay(previous, sc, coords, name):
    """Replay the small independent fits, validating the common count channels."""
    for scenario in ['drift', 'signal']:
        seed = PILOT[name]
        label = f'{seed}-{scenario}'
        root, = previous.glob(f'fit-{label}.*')
        values = calculate(sc, coords, root, seed)
        audit(values)
        with np.load(previous / (label + '.npz'), allow_pickle=False) as initial:
            key = initial['test']
            for col in ['distance', 'obs_n', 'obs_s', 'codon', 'empirical_all', 'ecs', 'codon_ecs']:
                np.testing.assert_allclose(values[col], initial[col][key][values['keep']], rtol=1.e-9, atol=1.e-12)
        print(name, label, 'matched the independent reconstruction', flush=True)


def initialize(sc, coords):
    global INPUTS
    INPUTS = (sc, coords)


def execute(directory, scenario, seed, source):
    sc, coords = INPUTS
    label = f'{seed}-{scenario}'
    output = directory / (label + '.npz')
    if output.exists():
        with np.load(output, allow_pickle=False) as result:
            if (result['seed'], str(result['arm']), str(result['source'])) != (seed, scenario, source):
                raise ValueError(f'Incompatible record for {label}.')
            audit(result)
            np.testing.assert_array_equal(result['truth'], sc.truth[scenario][result['keep']])
            return label, str(result['focal']), 0.
    started = monotonic()
    tips, actual = simulate(sc, scenario, seed)
    digest = focal_hash(sc, tips)
    with TemporaryDirectory(dir=directory, prefix=label + '.') as tmp:
        root = Path(tmp)
        sim.write_fasta({name: ''.join(sc.codons[tips[i]]) for i, name in sc.tips.items()}, root / 'tips.fa')
        try:
            refit(root, sc, seed, MODEL)
            values = calculate(sc, coords, root, seed)
            audit(values)
            keep = values['keep']
            np.savez_compressed(root / 'done.npz', seed=seed, arm=scenario, source=source, focal=digest,
                                truth=sc.truth[scenario][keep], actual=actual[keep], **values)
        except Exception:
            shutil.copytree(root, directory / ('failure-' + root.name))
            raise
        (root / 'done.npz').replace(output)
    return label, digest, monotonic() - started


def identity():
    digest = hashlib.sha256(fingerprint(FIRST).encode())
    inputs = [Path(__file__), HERE / 'weights.tsv']
    for folder, files in [
        ('composition', ['adaptive', 'apply_adaptive', 'compose', 'learn', 'predict_composition', 'known_rates']),
        ('coupling', ['coupling', 'site_background', 'unrounded']), ('replication', ['conditional']),
        ('sidechain', ['rate_oracle', 'geometry']), ('enzymes', ['holdouts'])]:
        inputs.extend(HERE.parent / ('ancestral_' + folder) / (key + '.py') for key in files)
    for path in inputs:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run(args):
    out = args.out.resolve()
    settings = dict(first=FIRST, seeds=24, arms=ARMS, model=MODEL, source=identity(),
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, iqtree=subprocess.check_output(['iqtree', '--version'],
                                                                            text=True).splitlines()[0])
    if not args.pilot:
        out.mkdir(exist_ok=args.resume)
        info = out / 'panel.json'
        if args.resume:
            if json.loads(info.read_text()) != settings:
                raise ValueError('Changed simulation parameters or numerical code.')
        else:
            info.write_text(json.dumps(settings, indent=2) + '\n')
    with TemporaryDirectory() as tmp:
        for name, source in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            sc, coords = scaffold(Path(tmp), name, source)
            if args.pilot:
                replay(out / name, sc, coords, name)
                continue
            directory = out / name
            directory.mkdir(exist_ok=args.resume)
            hashes = {}
            with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(sc, coords)) as pool:
                futures = {pool.submit(execute, directory, scenario, seed, settings['source']): (scenario, seed)
                           for seed in range(FIRST[name], FIRST[name] + settings['seeds']) for scenario in ARMS}
                for i, item in enumerate(as_completed(futures), 1):
                    label, value, elapsed = item.result()
                    hashes[futures[item]] = value
                    print(name, i, '/', len(futures), label, f'{elapsed:.2f}s', flush=True)
            for seed in range(FIRST[name], FIRST[name] + settings['seeds']):
                if hashes['drift', seed] != hashes['signal', seed]:
                    raise ValueError('Focal sequences differ within a paired experiment.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['pepc', 'pgk', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--pilot', action='store_true', help='Replay the previous single-rate pilot instead.')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
