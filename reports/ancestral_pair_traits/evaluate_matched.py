"""Compare paired single-rate and four-rate fits on exactly matched reconstructed inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from matched_refits import ARMS, BASES, FIRST, FITS, N, PROFILES, adjusted, digest, validate
from refit_sites import identity
from evaluate_refits import metrics, shifts
from distance_profile import bounds, frequencies, weighted_mean
from scores import log_change

ERRORS = ['contrast_error', 'profile_error', 'level_error']
SCORES = ['count_gain', 'allocation_gain']


def comparisons():
    yield 'global', 'raw'
    for original, prefix in [('global', ''), ('raw', 'raw_')]:
        for method in ['pair_', '']:
            focal = prefix + method + 'VAP'
            for other in ['VA', 'VAS']:
                yield focal, prefix + method + other
            yield focal, original
            yield prefix + method + 'VA', original
        yield prefix + 'pair_VAP', prefix + 'VAP'
    for version in ['joint_', 'split_']:
        for control in ['global', version + 'VA', version + 'VAS', 'VAP']:
            yield version + 'VAP', control
    yield 'split_VAP', 'joint_VAP'


def verify_single(data, earlier, seed, arm):
    with np.load(earlier / f'{seed}-{arm}.npz', allow_pickle=False) as previous:
        for key in previous:
            if key == 'source':
                continue
            if previous[key].dtype.kind == 'f':
                np.testing.assert_allclose(data[key], previous[key], rtol=1.e-9, atol=1.e-12, err_msg=key)
            else:
                np.testing.assert_array_equal(data[key], previous[key], err_msg=key)


def estimate(data):
    a, s = data['obs_n'], data['obs_s']
    for label in BASES:
        syn = data['codon_ecs' if label == 'codon' else 'ecs']
        prefix = label + '/'
        for ref in PROFILES:
            for key in [ref, *adjusted(ref)]:
                e = data[label] if key == 'raw' else data[prefix + key]
                count = log_change(a, e, data[label]) - (e - data[label]).sum()
                allocation = (0. if key == ref or 'pair_' in key else float(data[prefix + 'allocation/' + key]))
                for order, dist in [('inferred', data['distance']), ('true', data['truth'][:, 0])]:
                    band = np.searchsorted(np.quantile(dist, [.25, .5, .75]), dist)
                    yield dict(baseline=label, model=key, distance=order, mass=a.sum(), reference=ref,
                               count_gain=count, allocation_gain=allocation, slope=float(data[prefix + 'slope']),
                               **metrics(a, s, e, syn, data['truth'], band))


def records(folder, earlier):
    config = json.loads((folder / 'panel.json').read_text())
    old = json.loads((earlier / 'panel.json').read_text())
    source = digest()
    if (config['first'] != FIRST or config['seeds'] != N or config['arms'] != ARMS or config['fits'] != FITS
            or config['source'] != source or old['source'] != identity()):
        raise ValueError('Unexpected experiment settings.')
    for name, start in FIRST.items():
        for seed in range(start, start + N):
            focal = {}
            for arm in ARMS:
                both = {}
                for fit in FITS:
                    path = folder / name / f'{fit}-{seed}-{arm}.npz'
                    with np.load(path, allow_pickle=False) as record:
                        data = {k: record[k] for k in record}
                    validate(data, source, fit, arm, seed)
                    if fit == 'single':
                        verify_single(data, earlier / name, seed, arm)
                    both[fit] = data
                    if arm != 'signal':
                        np.testing.assert_array_equal(data['truth'][:, 1], data['truth'][:, 3])
                    focal[arm] = str(data['focal'])
                    for row in estimate(data):
                        yield dict(dataset=name, seed=seed, fit=fit, arm=arm, **row)
                for field in ['alignment', 'focal', 'pairs', 'truth', 'actual', 'keep']:
                    np.testing.assert_array_equal(both['single'][field], both['four'][field])
            if focal['drift'] != focal['signal']:
                raise ValueError('Focal sequences differ within paired experiment.')


def summarize(weights, diff, valid, mass=None):
    if mass is None:
        return weighted_mean(weights, np.where(valid, diff, np.nan))
    total = weights @ np.where(valid, mass, 0.)
    return np.divide(weights @ np.where(valid, diff, 0.), total,
                     out=np.full_like(total, np.nan), where=total > 0.)


def effects(rows, w):
    by_key = {(f, m): g.set_index('seed').sort_index() for (f, m), g in rows.groupby(['fit', 'model'])}
    seeds = next(iter(by_key.values())).index
    if not seeds.is_unique or len(seeds) != w.shape[1]:
        raise ValueError('Unexpected set of seeds.')
    inferred = rows.distance.iloc[0] == 'inferred'
    for method, control in comparisons():
        for field in ERRORS + (SCORES if inferred else []):
            if field == 'level_error' and method != 'global':
                continue
            if field == 'allocation_gain' and method == 'global':
                # Allocation changes are relative to the specified starting profile.
                continue
            diff, mass, include = {}, {}, {}
            for fit in FITS:
                a, b = by_key[fit, method], by_key[fit, control]
                np.testing.assert_array_equal(seeds, a.index)
                np.testing.assert_array_equal(seeds, b.index)
                np.testing.assert_array_equal(a.mass, b.mass)
                if method != 'global':
                    np.testing.assert_allclose(a.level, b.level, rtol=1.e-10, atol=1.e-12, equal_nan=True)
                change = (a[field] - b[field]).to_numpy()
                diff[fit] = -change if field in ERRORS else change
                mass[fit] = a.mass.to_numpy() if field in SCORES else None
                include[fit] = np.isfinite(change)
            both = include['four'] & include['single']
            results = {f: summarize(w, diff[f], include[f], mass[f]) for f in FITS}
            interaction = summarize(w, diff['four'], both, mass['four']) - summarize(
                w, diff['single'], both, mass['single'])
            for fit, values in [*results.items(), ('four_minus_single', interaction)]:
                valid = include.get(fit, both)
                lo, hi = bounds(values)
                yield dict(fit=fit, model=method, control=control, metric=field, valid=valid.sum(),
                           undefined=(~valid).sum(), gain=values[0], low=lo, high=hi)


def evaluate(data, out):
    keys = ['dataset', 'fit', 'arm', 'baseline', 'model', 'distance']
    rng = np.random.default_rng(82739)
    contrasts, signal = [], []
    for name, block in data.groupby('dataset'):
        weights = frequencies(block.seed.nunique(), rng, 5000)
        for (arm, base, order), group in block.groupby(['arm', 'baseline', 'distance']):
            for row in effects(group, weights):
                contrasts.append(dict(dataset=name, arm=arm, baseline=base, distance=order, **row))
        for (fit, base, model, order), group in block.groupby(['fit', 'baseline', 'model', 'distance']):
            for row in shifts(group, weights):
                signal.append(dict(dataset=name, fit=fit, baseline=base, distance=order, model=model, **row))
    totals = data.groupby(keys)[[*ERRORS, 'level', 'target_level', 'contrast', 'target_contrast', 'slope']]
    means = totals.mean()
    for key in ERRORS:
        means['valid_' + key] = totals.count()[key]
    out.mkdir()
    for title, frame in dict(genes=data, effects=pd.DataFrame(contrasts), shifts=pd.DataFrame(signal),
                             means=means.reset_index()).items():
        frame.to_csv(out / (title + '.tsv'), sep='\t', na_rep='NA', index=False, float_format='%.10g')
        print(title, len(frame), 'rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['folder', 'earlier', 'out']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(pd.DataFrame(records(args.folder, args.earlier)), args.out)
