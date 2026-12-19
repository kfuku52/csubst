"""Predict held-out pair and site counts after changing the posterior factorization."""
import argparse
from contextlib import chdir, redirect_stdout, redirect_stderr
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from projection import KEY, REPORTS, project
from calibration import calibrate, features
from coupling import MAPS, agreement, allocation_gain, calibrate as fit_bound

VIEWS = ('separate', 'joint_observed', 'joint_both')
DECAYS = ('global', 'contact', 'sequence', 'shuffle', 'global+contact')
EFFECTS = ['decay_' + k for k in DECAYS] + ['bounded_' + k for k in MAPS]


def setting(view, cb, data):
    frame = cb[KEY + ['fold_a', 'fold_b', 'dist_bl', 'terminal', 'sisters']].copy()
    if view == 'separate':
        y = data['separate_n']
        s = cb.OCSany2spe.to_numpy()
    else:
        y = data['observed_n']
        s = cb.joint_ocs.to_numpy()
    if view == 'joint_both':
        b = data['expected_n']
        gap = data['maximum_n'] - b
        es = cb.joint_ecs.to_numpy()
    else:
        b, gap = data['separate_ecn'], data['separate_gap']
        es = cb.codon_ECS.to_numpy()
    frame['OCNany2spe'], frame['OCSany2spe'] = y.sum(axis=1), s
    frame['codon'], frame['codon_ECS'] = b.sum(axis=1), es
    if view == 'joint_both':
        frame['base_allocation_change'] = allocation_gain(y, data['separate_ecn'], b)
    if (gap < 0.).any():
        raise ArithmeticError('Negative available agreement.')
    return frame, y, b, gap


def predict(view, cb, data, x, maps):
    frame, y, base, gap = setting(view, cb, data)
    group = cb[['fold_a', 'fold_b']].to_numpy()
    ids = cb[KEY].to_numpy()
    counts = [frame[k].to_numpy() for k in ('OCNany2spe', 'OCSany2spe', 'codon_ECS')]
    estimates = {name: np.full((len(cb), 2), np.nan) for name in EFFECTS}
    params = []
    for job in np.unique(group, axis=0):
        train = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        if not train.any() or np.intersect1d(ids[train], ids[test]).size:
            raise ValueError('Require nonempty training and disjoint branch sets.')
        background = dict(view=view, fold_a=job[0], fold_b=job[1], train=train.sum(), test=test.sum())
        e, obs = base[test], y[test]
        for name in DECAYS:
            key = 'decay_' + name
            scope = [x[k] for k in name.split('+')]
            fitted = calibrate(y[train], base[train], [m[train] for m in scope])
            pred = e * fitted.factors([m[test] for m in scope])
            estimates[key][test, 0] = pred.sum(axis=1)
            estimates[key][test, 1] = allocation_gain(obs, e, pred)
            params.append(dict(**background, model=key, value=fitted.beta[0],
                               second=fitted.beta[1] if len(scope) == 2 else np.nan, status='decay'))
        _, fits = fit_bound(base, gap, maps, train, counts)
        for name, fit in fits.items():
            key = 'bounded_' + name
            pred = e + fit.value * maps[name][test] * gap[test]
            estimates[key][test, 0] = pred.sum(axis=1)
            estimates[key][test, 1] = allocation_gain(obs, e, pred)
            params.append(dict(**background, model=key, value=fit.value, second=np.nan, status=fit.status))
    for name, values in estimates.items():
        if not np.isfinite(values[:, 0]).all() or (values[:, 0] < 0).any():
            raise ValueError(f'Invalid prediction in {view}, {name}.')
        frame['codon:' + name] = values[:, 0]
        frame['codon:' + name + ':allocation'] = values[:, 1]
    return frame, pd.DataFrame(params)


def compare_previous(frame, previous, coupled):
    """Recover two independent prior calculations when all projections are separate."""
    for source, names, prefix in [(previous, DECAYS, 'decay_'), (coupled, MAPS, 'bounded_')]:
        np.testing.assert_array_equal(source[KEY], frame[KEY])
        for name in names:
            for suffix in ('', ':allocation'):
                new_key = 'codon:' + prefix + name + suffix
                old_key = 'codon:' + name + suffix
                np.testing.assert_allclose(frame[new_key], source[old_key], rtol=1.e-9, atol=1.e-12,
                                           err_msg=new_key)


def fingerprint(root):
    here = Path(__file__).resolve().parent
    files = [here / k for k in ('messages.py', 'projection.py', 'fit.py')]
    files.extend(REPORTS / k for k in ['ancestral_coupling/coupling.py', 'ancestral_enzymes/holdouts.py',
                                       'ancestral_neighborhood/calibration.py'])
    files.extend(root / k for k in ('counts.tsv', 'contacts.tsv', 'complete', 'tips.fa', 'tree.nwk'))
    files.extend(sorted((root / 'iqtree').glob('*.iqtree')))
    output = hashlib.sha256()
    for file in files:
        output.update(hashlib.sha256(file.read_bytes()).digest())
    return output.hexdigest()


def fit(root, out, previous, coupled, cached=None):
    source = fingerprint(root)
    if (out / 'complete.json').is_file():
        if json.loads((out / 'complete.json').read_text())['source'] != source:
            raise ValueError(f'Inconsistent files in {out}. Use a fresh directory.')
        return
    if not (root / 'complete').is_file():
        raise ValueError(f'Unfinished model in {root}.')
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        if cached:
            cb = pd.read_table(cached / 'pairs.tsv')
            data = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False) for p in cached.glob('*.npy')}
        else:
            with TemporaryDirectory(dir=folder) as work, chdir(work), (folder / 'projection.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                cb, data = project(root)
        edges = pd.read_table(root / 'contacts.tsv')
        x = features(data['parent'], cb[KEY].to_numpy(), edges)
        maps = agreement(x)
        params = []
        for view in VIEWS:
            result, coefficients = predict(view, cb, data, x, maps)
            params.append(coefficients)
            if view == 'separate':
                compare_previous(result, pd.read_table(previous / 'heldout.tsv.gz'),
                                 pd.read_table(coupled / 'regular.tsv.gz'))
            result.to_csv(folder / (view + '.tsv.gz'), sep='\t', index=False, na_rep='NA',
                          float_format='%.17g', compression={'method': 'gzip', 'mtime': 0})
        pd.concat(params).to_csv(folder / 'coefficients.tsv', sep='\t', index=False, na_rep='NA')
        info = dict(dataset=root.name, source=source, pairs=len(cb), sisters=int(cb.sisters.sum()))
        (folder / 'complete.json').write_text(json.dumps(info, indent=2) + '\n')
        if out.exists():
            raise FileExistsError(out)
        folder.rename(out)
    print(root.name, len(cb), 'pairs and', int(cb.sisters.sum()), 'sister pairs verified.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fits', 'previous', 'coupled', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--cached-controls', type=Path, help='Use verified projections on PEPC and PGK.')
    parser.add_argument('--available', action='store_true', help='Skip incomplete enzyme fits.')
    args = parser.parse_args()
    table = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    names = ['PGK', 'PEPC'] if args.cached_controls else list(table[table.status == 'included'].gene)
    args.out.mkdir(exist_ok=True)
    for name in names:
        root = args.fits.resolve() / name
        previous = args.previous.resolve() / (name + '-pred' if args.cached_controls else name)
        coupled = args.coupled.resolve() / name
        cached = args.cached_controls.resolve() / name if args.cached_controls else None
        required = [root / 'complete', previous / 'heldout.tsv.gz', coupled / 'coefficients.tsv']
        if args.available and not all(p.exists() for p in required):
            continue
        fit(root, args.out.resolve() / name, previous, coupled, cached)


if __name__ == '__main__':
    main()
