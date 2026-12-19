"""Refit IQ-TREE and both CSUBST references, keeping compact per-pair results."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stdout, redirect_stderr
import hashlib
import json
import platform
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import scipy

import csubst

from generator import FOCAL, SCENARIOS, build_inputs, prepare, sim, simulate
from prediction import predict
from evaluate import arguments

SEEDS = {'PEPC': 110001, 'PGK': 120001}
MODELS = ('ECMK07+F', 'ECMK07+F+R4')


def focal_hash(sc, tips):
    return hashlib.sha256(np.stack([tips[i] for i in sc.focal]).astype('u1').tobytes()).hexdigest()


def refit(root, sc, seed, model):
    alignment = root / 'tips.fa'
    options = arguments(alignment, sc.tree, root / 'placeholder.iqtree')
    options[options.index('--random_seed')+1] = str(seed)
    base = options[:options.index('--iqtree_treefile')]
    sim.run_cli(root, 'urn.log', [*base, '--iqtree_model', model, '--iqtree_outdir', 'iqtree', '--outdir', 'urn'])
    report, = (root / 'iqtree').glob('*.iqtree')
    fitted, = [line.split(':', 1)[1].strip() for line in report.read_text().splitlines()
               if line.startswith('Model of substitution:')]
    if fitted != model:
        raise ValueError(f'Expected {model}, got {fitted}')
    args = arguments(alignment, sc.tree, report)
    args[args.index('--random_seed')+1] = str(seed)
    codon = args.copy()
    codon[codon.index('urn')] = 'codon_model'
    i = codon.index('--asrv')
    del codon[i:i+2]
    sim.run_cli(root, 'codon.log', [*codon, '--outdir', 'codon'])
    for method in ('urn', 'codon'):
        manifest = json.loads((root / method / 'csubst_search_run.json').read_text())
        if manifest['status'] != 'complete':
            raise RuntimeError(f'Incomplete {method} search.')
    return args


def initialize(work, name):
    global SCAFFOLD
    SCAFFOLD = prepare(work, name)


def run(job):
    directory, scenario, seed, model, keep = job
    sc = SCAFFOLD
    label = f'{seed}-{scenario}'
    out = directory / (label + '.npz')
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            assert (old['model'], old['seed'], old['scenario']) == (model, seed, scenario)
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
            args = refit(root, sc, seed, model)
            (root / 'projection').mkdir()
            with chdir(root / 'projection'), (root / 'predict.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                data = predict(root, args, sc)
            np.savez_compressed(root / 'result.npz', pairs=sc.pairs, test=sc.test, truth=sc.truth[scenario],
                                actual=actual, scenario=scenario, seed=seed, model=model, focal_hash=digest, **data)
        except Exception:
            shutil.copytree(root, directory / ('failure-' + root.name))
            raise
        if keep:
            shutil.copytree(root, directory / ('fit-' + root.name))
        (root / 'result.npz').replace(out)
    return label, digest, monotonic() - start


def fingerprint(names):
    here = Path(__file__).resolve().parent
    package = Path(csubst.__file__).resolve().parent
    paths = [here / file for file in ('generator.py', 'prediction.py', 'fit_panel.py')]
    paths += sorted(package.glob('*.py'))
    paths += [here.parent / 'structure_prior' / file for file in ('evaluate.py', 'panel.py', 'prior.py')]
    paths += [here.parent / 'ancestral_neighborhood' / file for file in ('calibration.py', 'prepare.py')]
    paths += [here.parent / 'omega_low_count_20261116' / 'epistasis_distance.py',
              here.parent / 'simulate_sensitivity_20261116' / 'run.py']
    for name in names:
        paths += [here.parent / 'structure_prior' / f'{name}.tsv',
                  here.parent / 'ancestral_neighborhood' / f'{name}.contacts.tsv']
        paths += [here.parents[1] / 'csubst/dataset' / f'{name}.{suffix}'
                  for suffix in ('tree.nwk', 'alignment.fa.iqtree')]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def settings(work, args, names):
    iqtree = subprocess.check_output(['iqtree', '--version'], text=True).splitlines()[0]
    inputs = dict(names=list(names), seeds=args.seeds, offset=args.offset, model=args.model,
                  scenarios=args.scenarios, iqtree=iqtree, source=fingerprint(names),
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  scipy=scipy.__version__)
    if args.resume:
        if json.loads((work / 'panel.json').read_text()) != inputs:
            raise ValueError('Settings differ from the original run.')
    else:
        work.mkdir()
        for name in names:
            build_inputs(work, name)
        (work / 'panel.json').write_text(json.dumps(inputs, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', type=int, default=96)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--model', choices=MODELS, default=MODELS[0])
    parser.add_argument('--name', choices=FOCAL)
    parser.add_argument('--scenarios', choices=SCENARIOS, nargs='+', default=list(SCENARIOS))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--keep-fits', action='store_true')
    args = parser.parse_args()
    if args.seeds < 1 or args.seeds > 10000 or args.jobs < 1 or len(set(args.scenarios)) != len(args.scenarios):
        parser.error('Use 1–10000 seeds, distinct scenarios and at least one worker.')
    names = [args.name] if args.name else list(FOCAL)
    work = args.work.resolve()
    settings(work, args, names)
    for name in names:
        start = SEEDS[name] + args.offset
        jobs = [(work / name, c, s, args.model, args.keep_fits)
                for s in range(start, start + args.seeds) for c in args.scenarios]
        with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(work, name)) as pool:
            pending = {pool.submit(run, job): job for job in jobs}
            hashes = {}
            try:
                for i, future in enumerate(as_completed(pending), 1):
                    label, digest, elapsed = future.result()
                    _, c, s, *_ = pending[future]
                    if c in ('signal', 'drift') and hashes.setdefault(s, digest) != digest:
                        raise AssertionError('The two scenarios do not have identical focal endpoints.')
                    print(name, i, '/', len(jobs), label, f'{elapsed:.2f}s', flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise


if __name__ == '__main__':
    main()
