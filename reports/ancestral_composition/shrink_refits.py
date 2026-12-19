"""Repeat the all-position attenuation study on the exact matched reconstruction inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import pandas as pd

from strength_grid import ALL as FIXED
from strength_grid import estimates
from all_sites import divergence, parent_distance, structural, unmasked_fold
from compose import HERE
from fit_all_sites import load_weights
from matched_refits import ARMS, BASES, FIRST, FITS, N, arguments, focal_hash, refit, scaffold, settings, sim
from matched_refits import simulate, validate
from refit_sites import study_inputs
from evaluate_refits import metrics
from scores import log_change

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_structure'))
from apply_varying import VARIABLE, version
from recovery import augment

ALL = [*FIXED, *VARIABLE]


def signature(matched):
    code = hashlib.sha256(matched['source'].encode())
    code.update(version().encode())
    for file in [Path(__file__), HERE.parent / 'ancestral_structure/recovery.py', HERE / 'all_weights.tsv',
                 *[HERE / (k + '.py') for k in
                 ('strength_grid', 'all_sites', 'fit_all_sites', 'predict_all_sites', 'predict_shrinkage',
                  'shrinkage', 'evaluate_refits')]]:
        code.update(hashlib.sha256(file.read_bytes()).digest())
    return dict(matched=matched, source=code.hexdigest())


def reuse(archive, target):
    """Read only the IQ-TREE inputs and the two completed CSUBST tables from a local cache."""
    with ZipFile(archive) as z:
        if z.read('tips.fa') != (target / 'tips.fa').read_bytes():
            raise ValueError('Different simulated tips in the saved fit.')
        report, = [k for k in z.namelist() if k.startswith('iqtree/') and k.endswith('.iqtree')]
        if len(Path(report).parts) != 2:
            raise ValueError('Unexpected path in fit cache.')
        (target / 'iqtree').mkdir()
        for ext in ['state', 'log', 'iqtree', 'rate', 'treefile', 'state.csubst-manifest.json']:
            key = Path(report).with_suffix('.' + ext)
            if ext.endswith('json') and str(key) not in z.namelist():
                continue
            dest = target / 'iqtree' / key.name
            dest.write_bytes(z.read(str(key)))
        for name in ['codon', 'urn']:
            info = json.loads(z.read(name + '/csubst_search_run.json'))
            if info['status'] != 'complete':
                raise ValueError('Unfinished search.')
            (target / name).mkdir()
            (target / name / 'csubst_cb_2.tsv').write_bytes(z.read(name + '/csubst_cb_2.tsv'))


def score(reference, y, parent, profiles, pairs, test, mapping):
    tv, valid = parent_distance(parent, pairs)
    g = divergence(tv, valid)
    fold = unmasked_fold(tv, valid, ~test, test, mapping)
    n, s = reference['obs_n'], reference['obs_s']
    weights = load_weights(HERE / 'all_weights.tsv')
    for label in BASES:
        syn = reference['codon_ecs' if label == 'codon' else 'ecs']
        totals, gains, params = estimates(y, profiles[label], g, valid, ~test, fold, weights[label])
        np.testing.assert_allclose(totals['raw'], reference[label], rtol=1.e-9, atol=1.e-12)
        augment(label, y, profiles[label], g, ~test, fold, totals, gains, params)
        if set(totals) != set(ALL) or set(gains) != set(ALL):
            raise ValueError('Unexpected set of estimators.')
        for model in ALL:
            e = totals[model]
            count = log_change(n, e, reference[label]) - (e - reference[label]).sum()
            for order, dist in [('inferred', reference['distance']), ('true', reference['truth'][:, 0])]:
                band = np.searchsorted(np.quantile(dist, [.25, .5, .75]), dist)
                row = metrics(n, s, e, syn, reference['truth'], band)
                yield dict(baseline=label, model=model, distance=order, mass=n.sum(), count_gain=count,
                           allocation_gain=gains[model].sum(), **params, **row)


def initialize(sc, coords):
    global STUDY
    STUDY = sc, structural(coords)


def calculate(folder, out, cache, source, name, fit, seed, arm):
    sc, mapping = STUDY
    tag = f'{fit}-{seed}-{arm}'
    result = out / (tag + '.tsv')
    started = monotonic()
    with np.load(folder / (tag + '.npz'), allow_pickle=False) as record:
        data = {k: record[k] for k in record}
    validate(data, source, fit, arm, seed)
    if result.is_file():
        previous = pd.read_table(result)
        if set(previous.alignment) != {str(data['alignment'])} or len(previous) != len(ALL)*4:
            raise ValueError('Unexpected table on resume.')
        return tag, 'verified', 0.
    tips, actual = simulate(sc, arm, seed)
    np.testing.assert_array_equal(actual[data['keep']], data['actual'])
    np.testing.assert_array_equal(sc.truth[arm][data['keep']], data['truth'])
    if focal_hash(sc, tips) != str(data['focal']):
        raise ValueError('Different focal tips.')
    archive = None if cache is None else cache / (name + '-' + tag + '.zip')
    copied = archive is not None and archive.is_file()
    with TemporaryDirectory(dir=out, prefix=tag + '.') as tmp:
        root = Path(tmp).resolve()
        fasta = root / 'tips.fa'
        sim.write_fasta({v: ''.join(sc.codons[tips[k]]) for k, v in sc.tips.items()}, fasta)
        if hashlib.sha256(fasta.read_bytes()).hexdigest() != str(data['alignment']):
            raise ValueError('Different simulated alignment.')
        if copied:
            reuse(archive, root)
        else:
            refit(root, sc, seed, FITS[fit])
        report, = (root / 'iqtree').glob('*.iqtree')
        model, = [k.split(':', 1)[1].strip() for k in report.read_text().splitlines()
                  if k.startswith('Model of substitution:')]
        if model != FITS[fit]:
            raise ValueError('Wrong rate model.')
        opts = arguments(fasta, sc.tree, report)
        opts[opts.index('--random_seed') + 1] = str(seed)
        (root / 'projection').mkdir()
        with chdir(root / 'projection'), (root / 'check.log').open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            pairs, test, y, parent, profiles, raw = study_inputs(sc, opts, root)
        for key, array in raw.items():
            if array.dtype.kind == 'f':
                np.testing.assert_allclose(array, data[key], rtol=1.e-9, atol=1.e-12, err_msg=key)
            else:
                np.testing.assert_array_equal(array, data[key], err_msg=key)
        rows = [dict(dataset=name, seed=seed, arm=arm, fit=fit, alignment=str(data['alignment']), **row)
                for row in score(data, y, parent, profiles, pairs, test, mapping)]
        temp = root / 'result.tsv'
        pd.DataFrame(rows).to_csv(temp, sep='\t', index=False, na_rep='NA', float_format='%.17g')
        temp.replace(result)
    return tag, 'cached' if copied else 'refit', monotonic() - started


def run(args):
    config = settings()
    if config != json.loads((args.matched / 'panel.json').read_text()):
        raise ValueError('Use the same matched experiment version and software.')
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    metadata = signature(config)
    manifest = out / 'panel.json'
    if args.resume:
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError('Changed inputs, code or software.')
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
    with TemporaryDirectory() as tmp:
        for name, source in [('PEPC', args.pepc), ('PGK', args.pgk)]:
            folder = args.matched.resolve() / name
            dest = out / name
            dest.mkdir(exist_ok=args.resume)
            tasks = [(f, seed, a) for f in FITS for seed in range(FIRST[name], FIRST[name]+N) for a in ARMS
                     if not args.available or (folder / f'{f}-{seed}-{a}.npz').exists()]
            if not tasks:
                continue
            sc, coords = scaffold(Path(tmp), name, source.resolve())
            with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(sc, coords)) as pool:
                futures = [pool.submit(calculate, folder, dest, args.cache, config['source'], name, *task)
                           for task in tasks]
                for i, future in enumerate(as_completed(futures), 1):
                    tag, mode, elapsed = future.result()
                    print(name, i, '/', len(tasks), tag, mode, f'{elapsed:.2f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['pepc', 'pgk', 'matched', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--cache', type=Path, help='Optional saved intermediate fit archives from the matched run.')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--available', action='store_true', help='Only replay completed matched reconstructions.')
    run(parser.parse_args())
