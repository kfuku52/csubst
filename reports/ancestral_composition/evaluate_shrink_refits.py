"""Audit replays against the paired fits, then resample whole seeds across all estimators."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shrink_refits import ALL, ARMS, BASES, FIRST, FITS, FIXED, N, VARIABLE, settings, signature, validate
from evaluate_varying import PRIMARY
from evaluate_matched import ERRORS, SCORES, summarize
from evaluate_refits import metrics, shifts
from distance_profile import QUARTILES, bounds, dispersion, frequencies, log_omega

ORDERS = ['inferred', 'true']
PARAMS = ['raw_slope', 'slope', 'r_global', 't', 'r_site', 'h']
IDENTITY = ['dataset', 'seed', 'arm', 'fit']
TESTS = [('global', 'raw'), ('damped_global', 'raw'), ('damped_global', 'global')]
for prefix in ['', 'damped_']:
    for objective in ['site', 'pair']:
        m = prefix + objective + '_'
        TESTS.extend((m + 'VAP', other) for other in ['raw', prefix + 'global', m + 'VA', m + 'VAS'])
for objective in ['site_', 'pair_']:
    TESTS.extend(('damped_' + objective + k, objective + k) for k in ['VA', 'VAP'])
for key in ['pair_VA', 'pair_VAP']:
    for a, b in [('local_', ''), ('slope_', ''), ('damped_', 'slope_'), ('damped_', 'local_')]:
        TESTS.append((a + key, b + key))
TESTS.extend([(p + 'pair_VAP', p + 'pair_VA') for p in ['slope_', 'local_']])
# The empirical profiles label the unadjusted counts "none".
DECAY = [(k, 'raw' if other == 'none' else other) for k, other in PRIMARY]
DECAY.extend([('common_VA', 'raw'), ('smooth_VAP', 'raw'), ('local_VAP', 'raw')])


def verify_group(group, raw, base, order):
    frame = group.set_index('model')
    n, s = raw['obs_n'], raw['obs_s']
    es = raw['codon_ecs' if base == 'codon' else 'ecs']
    truth = raw['truth']
    distance = raw['distance'] if order == 'inferred' else truth[:, 0]
    band = np.searchsorted(np.quantile(distance, [.25, .50, .75]), distance)
    expected = metrics(n, s, raw[base], es, truth, band)
    expected.update(mass=n.sum(), count_gain=0., allocation_gain=0.)
    np.testing.assert_allclose(frame.loc['raw', list(expected)].to_numpy(float), list(expected.values()),
                               rtol=1.e-9, atol=1.e-12)
    for field in ['mass', 'target_level', 'target_contrast']:
        np.testing.assert_allclose(frame[field], expected[field], rtol=1.e-9, atol=1.e-12)
    actual = np.array([np.bincount(band, weights=v, minlength=4)
                       for v in (truth[:, 3], truth[:, 2], truth[:, 1], truth[:, 2])]).T
    logs = frame[QUARTILES].to_numpy()
    np.testing.assert_allclose(frame.profile_error, dispersion(logs, log_omega(actual))[:, 0], atol=1.e-12)
    np.testing.assert_allclose(frame.contrast, logs[:, 0] - logs[:, -1], atol=1.e-12)
    for key in ['level', 'contrast']:
        np.testing.assert_allclose(frame[key + '_error'], np.abs(frame[key] - frame['target_' + key]), atol=1.e-12)
    for key in ['common_VAP', 'common_VAS']:
        np.testing.assert_array_equal(frame.loc[key, [*ERRORS, *SCORES, *QUARTILES]].to_numpy(float),
                                      frame.loc['common_VA', [*ERRORS, *SCORES, *QUARTILES]].to_numpy(float))
    for prefix, cross in [('', 'local_'), ('damped_', 'slope_')]:
        ref = prefix + 'global'
        same = [k for k in ALL if k.startswith((prefix + 'site_', prefix + 'pair_', cross + 'pair_'))]
        np.testing.assert_allclose(frame.loc[same, 'level'], frame.loc[ref, 'level'], atol=1.e-12, rtol=1.e-10)
        direct = [k for k in same if 'pair_' in k]
        np.testing.assert_allclose(frame.loc[direct, 'allocation_gain'], frame.loc[ref, 'allocation_gain'], atol=1.e-12)


def audit(frame, raw, case):
    fields = ['baseline', 'model', 'distance']
    expected = pd.MultiIndex.from_product([BASES, ALL, ORDERS])
    if (frame.duplicated(fields).any() or set(frame.set_index(fields).index) != set(expected)
            or set(frame.alignment) != {str(raw['alignment'])}
            or any(set(frame[k]) != {x} for k, x in zip(IDENTITY, case, strict=True))):
        raise ValueError('Inconsistent replay identity, alignment or estimators.')
    if (not np.isfinite(frame[PARAMS]).all().all() or (frame[PARAMS] < 0.).any().any()
            or (frame[['t', 'h', 'r_site', 'r_global']] > 1.).any().any()
            or (frame.groupby('baseline')[PARAMS].nunique() != 1).any().any()):
        raise ValueError('Invalid background coefficients.')
    np.testing.assert_allclose(frame.slope, frame.raw_slope * frame.r_global, atol=1.e-13)
    np.testing.assert_allclose(frame.h, frame.t * frame.r_site, atol=1.e-13)
    constant = ['mass', *SCORES, 'level', 'target_level', 'level_error']
    indices = ['baseline', 'model']
    a, b = [frame[frame.distance == d].set_index(indices)[constant].sort_index() for d in ORDERS]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1.e-10, atol=1.e-12)
    for (label, order), group in frame.groupby(['baseline', 'distance']):
        verify_group(group, raw, label, order)


def records(root, matched, *, available=False):
    config = settings()
    if (json.loads((matched / 'panel.json').read_text()) != config
            or json.loads((root / 'panel.json').read_text()) != signature(config)):
        raise ValueError('Mismatched reconstruction or version.')
    for name, start in FIRST.items():
        for seed in range(start, start + N):
            focal = {}
            for arm in ARMS:
                reference = None
                for fit in FITS:
                    tag = f'{fit}-{seed}-{arm}'
                    file = root / name / (tag + '.tsv')
                    if available and not file.exists():
                        continue
                    with np.load(matched / name / (tag + '.npz'), allow_pickle=False) as record:
                        raw = {k: record[k] for k in record}
                    validate(raw, config['source'], fit, arm, seed)
                    if reference is not None:
                        for k in ['alignment', 'focal', 'pairs', 'truth', 'keep', 'actual']:
                            np.testing.assert_array_equal(raw[k], reference[k])
                    reference = raw
                    focal[arm] = str(raw['focal'])
                    frame = pd.read_table(file)
                    audit(frame, raw, (name, seed, arm, fit))
                    yield frame
            if 'drift' in focal and 'signal' in focal and focal['drift'] != focal['signal']:
                raise ValueError('Signal and drift lack paired focal sequences.')


def paired(group, weights, tests=TESTS, *, scores=SCORES):
    blocks = {key: row.set_index('seed').sort_index() for key, row in group.groupby(['fit', 'model'])}
    seeds = next(iter(blocks.values())).index
    if not seeds.is_unique or len(seeds) != weights.shape[1] or any(not v.index.equals(seeds) for v in blocks.values()):
        raise ValueError('Seed mismatch.')
    for model, control in tests:
        for field in ERRORS + (scores if group.distance.iloc[0] == 'inferred' else []):
            change, mass, keep = {}, {}, {}
            for fit in FITS:
                a, b = blocks[fit, model], blocks[fit, control]
                change[fit] = (a[field] - b[field]).to_numpy() * (-1. if field in ERRORS else 1.)
                mass[fit] = a.mass.to_numpy() if field in scores else None
                keep[fit] = np.isfinite(change[fit])
                if field in scores:
                    keep[fit] &= mass[fit] > 0.
            joint = keep['four'] & keep['single']
            means = {f: summarize(weights, change[f], keep[f], mass[f]) for f in FITS}
            means['four_minus_single'] = (summarize(weights, change['four'], joint, mass['four'])
                                          - summarize(weights, change['single'], joint, mass['single']))
            for fit, values in means.items():
                lo, hi = bounds(values)
                valid = keep.get(fit, joint)
                yield dict(fit=fit, model=model, control=control, metric=field, valid=valid.sum(),
                           undefined=(~valid).sum(), gain=values[0], low=lo, high=hi)


def evaluate(data, out, *, tests=TESTS, params=PARAMS, scores=SCORES):
    keys = ['dataset', 'fit', 'arm', 'baseline', 'model', 'distance']
    rng = np.random.default_rng(82739)
    effects, signal = [], []
    for name, block in data.groupby('dataset'):
        weights = frequencies(block.seed.nunique(), rng, 5000)
        for (arm, base, order), group in block.groupby(['arm', 'baseline', 'distance']):
            for row in paired(group, weights, tests, scores=scores):
                effects.append(dict(dataset=name, arm=arm, baseline=base, distance=order, **row))
        for (fit, base, model, order), group in block.groupby(['fit', 'baseline', 'model', 'distance']):
            for row in shifts(group, weights):
                signal.append(dict(dataset=name, fit=fit, baseline=base, distance=order, model=model, **row))
    totals = data.groupby(keys)[[*ERRORS, 'level', 'target_level', 'contrast', 'target_contrast', *params]]
    means = totals.mean()
    for key in ERRORS:
        means['valid_' + key] = totals.count()[key]
    out.mkdir()
    for title, table in dict(effects=pd.DataFrame(effects), shifts=pd.DataFrame(signal),
                             means=means.reset_index()).items():
        table.to_csv(out / (title + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(title, len(table), 'rows', flush=True)


def summaries(data, out):
    evaluate(data[data.model.isin(FIXED)], out)
    decay = data[data.model.isin(['raw', 'global', *VARIABLE])]
    evaluate(decay, out / 'varying', tests=DECAY, params=['raw_slope'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'matched']:
        parser.add_argument(name, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path)
    action.add_argument('--audit-available', action='store_true')
    args = parser.parse_args()
    data = pd.concat(records(args.root, args.matched, available=args.audit_available), ignore_index=True)
    print(len(data), 'predictions verified', flush=True)
    if args.out:
        summaries(data, args.out)
