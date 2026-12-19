"""Compare reconstructed omegaC to known generating targets with paired seed intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from refit_sites import ARMS, BASES, ESTIMATORS, FIRST, MODEL, audit, identity
from distance_profile import bounds, dispersion, frequencies, log_omega, weighted_mean
from scores import log_change

LOSSES = ['contrast_error', 'profile_error', 'level_error']
SCORES = ['count_gain', 'allocation_gain']
COMPARISONS = [('global', 'raw')]
for version in ['', 'joint_', 'split_']:
    COMPARISONS.extend((version + 'VAP', ref) for ref in ['global', version + 'VA', version + 'VAS'])
COMPARISONS.extend([('split_VAP', 'joint_VAP'), ('split_VAP', 'VAP'), ('joint_VAP', 'VAP')])


def metrics(obs, syn, e, s, truth, band):
    def totals(row):
        return np.bincount(band, weights=row, minlength=4)

    counts = np.stack([totals(a) for a in [obs, syn, e, s]], axis=1)
    _, null_n, null_s, generating_n = truth.T
    target = np.stack([totals(a) for a in [generating_n, null_s, null_n, null_s]], axis=1)
    levels = log_omega(counts.sum(axis=0))
    goal = log_omega(target.sum(axis=0))
    q = log_omega(counts)
    true_q = log_omega(target)
    near = q[0] - q[-1]
    true_near = true_q[0] - true_q[-1]
    return dict(level=levels, target_level=goal, level_error=abs(levels-goal),
                contrast=near, target_contrast=true_near, contrast_error=abs(near-true_near),
                profile_error=dispersion(q, true_q)[0], **{f'q{i + 1}': v for i, v in enumerate(q)})


def estimate(data):
    a, b = data['obs_n'], data['obs_s']
    for label in BASES:
        s = data['codon_ecs' if label == 'codon' else 'ecs']
        ref = data[label + '/global']
        for key in ESTIMATORS:
            e = data[label] if key == 'raw' else data[label + '/' + key]
            count = log_change(a, e, ref) - (e - ref).sum()
            allocation = data.get(label + '/allocation/' + key, 0. if key == 'global' else np.nan)
            values = data.get(label + '/strengths/' + key.removeprefix('split_'), [np.nan] * 2)
            t, u = values if key.startswith('split_') else [np.nan, np.nan]
            for order, dist in [('inferred', data['distance']), ('true', data['truth'][:, 0])]:
                band = np.searchsorted(np.quantile(dist, [.25, .5, .75]), dist)
                yield dict(baseline=label, model=key, distance=order, mass=a.sum(), count_gain=count,
                           allocation_gain=float(allocation), t=t, u=u, **metrics(a, b, e, s, data['truth'], band))


def load(folder):
    config = json.loads((folder / 'panel.json').read_text())
    if (config['first'] != FIRST or config['seeds'] != 24 or config['arms'] != ARMS
            or config['model'] != MODEL or config['source'] != identity()):
        raise ValueError('Unexpected input settings.')
    for name, start in FIRST.items():
        for seed in range(start, start + config['seeds']):
            hashes, pairs = {}, None
            for arm in ARMS:
                path = folder / name / f'{seed}-{arm}.npz'
                with np.load(path, allow_pickle=False) as record:
                    data = {k: record[k] for k in record}
                if (data['seed'], str(data['arm']), str(data['source'])) != (seed, arm, config['source']):
                    raise ValueError(f'Bad input record {path.name}')
                audit(data)
                if pairs is not None:
                    np.testing.assert_array_equal(pairs, data['pairs'])
                pairs = data['pairs']
                hashes[arm] = str(data['focal'])
                if arm != 'signal':
                    np.testing.assert_array_equal(data['truth'][:, 1], data['truth'][:, 3])
                for row in estimate(data):
                    yield dict(dataset=name, seed=seed, arm=arm, **row)
            if hashes['drift'] != hashes['signal']:
                raise ValueError('Focal states changed in the paired contrast.')


def scores(rows, weights):
    values = {k: part.set_index('seed').sort_index() for k, part in rows.groupby('model')}
    for model, control in COMPARISONS:
        a, b = values[model], values[control]
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_array_equal(a.mass, b.mass)
        if control != 'raw':
            np.testing.assert_allclose(a.level, b.level, rtol=1.e-10, atol=1.e-12, equal_nan=True)
        for outcome in [*LOSSES, *SCORES]:
            if ((outcome == 'allocation_gain' and control in ['raw', 'joint_VAP'])
                    or (outcome == 'level_error' and control != 'raw')):
                continue
            if outcome in SCORES and a.distance.iloc[0] == 'true':
                continue
            diff = (a[outcome] - b[outcome]).to_numpy()
            valid = np.isfinite(diff)
            if outcome in LOSSES:
                change = weighted_mean(weights, -diff)
            else:
                mass = weights @ np.where(valid, a.mass, 0.)
                change = np.divide(weights @ np.where(valid, diff, 0.), mass,
                                   out=np.full_like(mass, np.nan), where=mass > 0.)
            low, high = bounds(change)
            yield dict(model=model, control=control, metric=outcome, valid=valid.sum(), undefined=(~valid).sum(),
                       gain=change[0], low=low, high=high)


def shifts(rows, weights):
    by_arm = {arm: group.set_index('seed').sort_index() for arm, group in rows.groupby('arm')}
    for field in ['contrast', 'level']:
        delta = by_arm['signal'][field] - by_arm['drift'][field]
        target = by_arm['signal']['target_' + field] - by_arm['drift']['target_' + field]
        valid = np.isfinite(delta) & np.isfinite(target)
        moved = weighted_mean(weights, delta.where(valid).to_numpy())
        expected = weighted_mean(weights, target.where(valid).to_numpy())
        lo, hi = bounds(moved - expected)
        yield dict(metric=field, valid=valid.sum(), undefined=(~valid).sum(), recovered=moved[0],
                   target=expected[0], bias=moved[0] - expected[0], low=lo, high=hi)


def evaluate(data, out):
    rng = np.random.default_rng(82341)
    effects, signal = [], []
    keys = ['dataset', 'arm', 'baseline', 'model', 'distance']
    for name, block in data.groupby('dataset'):
        w = frequencies(block.seed.nunique(), rng, 5000)
        for (arm, label, order), group in block.groupby(['arm', 'baseline', 'distance']):
            for row in scores(group, w):
                effects.append(dict(dataset=name, arm=arm, baseline=label, distance=order, **row))
        for (label, model, order), group in block.groupby(['baseline', 'model', 'distance']):
            for row in shifts(group, w):
                signal.append(dict(dataset=name, baseline=label, distance=order, model=model, **row))
    summary = data.groupby(keys)[[*LOSSES, 'level', 'target_level', 'contrast', 'target_contrast', 't', 'u']]
    means = summary.mean()
    for field in LOSSES:
        means['valid_' + field] = summary.count()[field]
    out.mkdir()
    for key, table in dict(genes=data, effects=pd.DataFrame(effects), shifts=pd.DataFrame(signal),
                           means=means.reset_index()).items():
        table.to_csv(out / (key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(key, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    evaluate(pd.DataFrame(load(args.folder)), args.out)
