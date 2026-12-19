"""Repeat the independent four-rate validation from refitted synthetic tips."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stdout, redirect_stderr
import hashlib
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from csubst import ete

from apply_model import BASES, adjust, leaf_ids, profiles
from coupling import agreement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from fit_panel import fingerprint, focal_hash, refit
from generator import FOCAL, build_inputs, prepare, sim, simulate
from prediction import counts, divergence, fit_effects
from prepare import codon_profiles, load, matches, urn_profiles
from evaluate import arguments

SCENARIOS = ('rates', 'contact', 'random', 'drift', 'signal', 'contact_signal')
FIRST = {'PEPC': 310001, 'PGK': 320001}
MODEL = 'ECMK07+F+R4'


def projected(root, sc, args):
    """Retain the match profiles needed for the saturation bound."""
    pairs, test = sc.pairs, sc.test
    full = np.ones(len(test), dtype=bool)
    out = counts(root, pairs)
    args = [*args, '--max_arity', '3']
    codon = codon_profiles(args, root)
    g, data, pooled, n = load(args)
    tips = {int(ete.get_prop(t, 'numerical_label')): t.name for t in ete.iter_leaves(g['tree'])}
    if tips != sc.tips:
        raise ValueError('Unexpected branch labels after reconstruction.')
    train = np.setdiff1d(g['_asrv_training_ids'], sc.focal)
    internal = np.setdiff1d(train, leaf_ids(g['tree']))
    if (not np.isin(pairs[~test], train).all() or np.isin(pairs[test], train).any() or
            np.isin(pairs, internal).any()):
        raise AssertionError('Invalid branch holdout.')

    def by_branch(raw):
        return raw.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1)

    observed = by_branch(g['_endpoint_tensors']['N'].project('any2spe').toarray())
    y = matches(observed, pairs)
    np.testing.assert_allclose(y.sum(axis=1), out['obs_n'], rtol=1.e-9, atol=1.e-12)
    empirical = matches(urn_profiles(g, data, g['_asrv_training_ids'], pooled.n_rate), pairs)
    np.testing.assert_allclose(empirical.sum(axis=1), out['empirical_all'], rtol=1.e-9, atol=1.e-12)
    x, out['tv'] = divergence(data.aa_parent[data.aa_rows], pairs, sc.edges, out['distance'])
    maps = agreement(x)
    for label in BASES:
        if label == 'codon':
            u, m = by_branch(codon), None
            expected_s = out['codon_ecs']
        else:
            u, m, weight = profiles(g, data, n, train if label == 'N_moment' else internal)
            out['weight' if label == 'N_moment' else 'internal_weight'] = weight
            expected_s = out['ecs']
        values, allocation, coeffs = adjust(label, u, m, pairs, y, out['obs_s'], expected_s, maps, ~test, full)
        if label == 'codon':
            np.testing.assert_allclose(values[label], out['codon'], rtol=1.e-9, atol=1.e-12)
        if label == 'N_moment':
            single = matches(u, pairs)
            out['N'] = single.sum(axis=1)
            np.testing.assert_allclose((single * m).sum(axis=1), values[label], rtol=1.e-12, atol=1.e-14)
            decay, slopes = fit_effects(y, single * m, x, test)
            out.update(decay)
            out.update({'beta_' + key: beta for key, beta in slopes.items()})
        for key, value in values.items():
            if (value < 0).any() or (not key.endswith(':intercept') and not np.isfinite(value).all()):
                raise ValueError(f'Invalid expected counts for {key}.')
        out.update(values)
        out.update({'allocation/' + key: v[test].sum() for key, v in allocation.items()})
        for row in coeffs:
            key = label + ':' + row['model']
            out['lambda/' + key] = row['coefficient']
            out['status/' + key] = row['status']
        out['scale/' + label] = coeffs[0]['scale']
    return out


def evaluate(root, sc, seed):
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', sc.tree, report)
    args[args.index('--random_seed')+1] = str(seed)
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'calibration.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        return projected(root, sc, args)


def replay(pilot):
    """Use the original prediction pipeline as an independent end-to-end reference."""
    for name in json.loads((pilot / 'panel.json').read_text())['names']:
        sc = prepare(pilot, name)
        for path in sorted((pilot / name).glob('*.npz')):
            root, = path.parent.glob(f'fit-{path.stem}.*')
            with np.load(path, allow_pickle=False) as old:
                data = evaluate(root, sc, int(old['seed']))
                for key in old:
                    if key in ('model', 'seed', 'scenario', 'focal_hash', 'truth', 'actual', 'pairs', 'test'):
                        continue
                    np.testing.assert_allclose(data[key], old[key], rtol=1.e-9, atol=1.e-12, err_msg=key)
            print('Verified', name, path.stem, flush=True)


def initialize(work, name):
    global SCAFFOLD
    SCAFFOLD = prepare(work, name)


def execute(job):
    directory, scenario, seed, source = job
    sc = SCAFFOLD
    label = f'{seed}-{scenario}'
    out = directory / (label + '.npz')
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            assert (old['source'], old['seed'], old['scenario']) == (source, seed, scenario)
            np.testing.assert_array_equal(old['pairs'], sc.pairs)
            np.testing.assert_array_equal(old['truth'], sc.truth[scenario])
            return label, str(old['focal_hash']), 0.
    start = monotonic()
    tips, actual = simulate(sc, scenario, seed)
    digest = focal_hash(sc, tips)
    with TemporaryDirectory(dir=directory, prefix=label + '.') as tmp:
        root = Path(tmp)
        sim.write_fasta({name: ''.join(sc.codons[tips[i]]) for i, name in sc.tips.items()}, root / 'tips.fa')
        try:
            refit(root, sc, seed, MODEL)
            data = evaluate(root, sc, seed)
            np.savez_compressed(root / 'result.npz', pairs=sc.pairs, test=sc.test, truth=sc.truth[scenario],
                                actual=actual, scenario=scenario, seed=seed, model=MODEL, source=source,
                                focal_hash=digest, **data)
        except Exception:
            shutil.copytree(root, directory / ('failure-' + root.name))
            raise
        (root / 'result.npz').replace(out)
    return label, digest, monotonic() - start


def panel(work, jobs, seeds, resume):
    key = hashlib.sha256(fingerprint(FOCAL).encode())
    for filename in ['coupling.py', 'apply_model.py', 'reconstruct.py']:
        key.update(Path(__file__).with_name(filename).read_bytes())
    source = key.hexdigest()
    config = dict(source=source, seeds=seeds, names=list(FOCAL), scenarios=list(SCENARIOS),
                  model=MODEL, starts=FIRST, python=platform.python_version(), numpy=np.__version__,
                  iqtree=subprocess.check_output(['iqtree', '--version'], text=True).splitlines()[0])
    if resume:
        if json.loads((work / 'panel.json').read_text()) != config:
            raise ValueError('Run settings or source differ.')
    else:
        work.mkdir()
        for name in FOCAL:
            build_inputs(work, name)
        (work / 'panel.json').write_text(json.dumps(config, indent=2) + '\n')
    for name in FOCAL:
        queue = [(work / name, case, seed, source)
                 for seed in range(FIRST[name], FIRST[name] + seeds) for case in SCENARIOS]
        with ProcessPoolExecutor(jobs, initializer=initialize, initargs=(work, name)) as pool:
            pending = {pool.submit(execute, job): job for job in queue}
            hashes = {}
            try:
                for i, future in enumerate(as_completed(pending), 1):
                    label, digest, elapsed = future.result()
                    _, case, seed, _ = pending[future]
                    if case in ('signal', 'drift') and hashes.setdefault(seed, digest) != digest:
                        raise AssertionError('Focal endpoint hash mismatch.')
                    print(name, i, '/', len(queue), label, f'{elapsed:.2f}s', flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--seeds', type=int, default=32, choices=range(1, 33), metavar='1-32')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.replay:
        replay(args.work.resolve())
    else:
        panel(args.work.resolve(), args.jobs, args.seeds, args.resume)
