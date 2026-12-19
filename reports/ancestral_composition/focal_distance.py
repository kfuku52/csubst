"""Optional, descriptive distance checks for the focal group. Never fit a correction on focal outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from all_sites import calibrate, features
import estimate as common
from scores import score
from slopes import TERMS, fit_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_structure'))
from distance_trend import axes, offset_fit

METHOD = 'quartiles_and_offset_slopes'
SUMMARY = 'distance.tsv'
EFFECTS = 'distance_effects.tsv'
MATCHED = 'matched_pairs.tsv.gz'
COEFFICIENTS = 'matched_coefficients.tsv'
CONTACTS = 'contacts.tsv'
COUNTS = ['OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe']
NAMES = {'free': 'combined', 'common': 'capped', 'fixed': 'fixed'}


def matched_features(parent, pairs, edges, wide):
    maps = features(parent, pairs, edges)
    keep = maps['global'] >= 0.
    for term in TERMS:
        np.testing.assert_array_equal(keep, maps[term] >= 0.)
    np.testing.assert_array_equal(maps['global'][keep], wide[keep])
    return maps


def models(obs, base, maps):
    for term in TERMS:
        yield term, [term], calibrate(obs, base, [maps[term]])
    for name, keys, fit in fit_models(obs, base, maps):
        kind, _, term = name.partition('_')
        if term:
            name = NAMES[kind] + ('' if term == 'contact' else '_' + term)
        yield name, keys, fit


def matched(out, label, base, obs, syn, maps, test, tolerance):
    """Estimate slopes and site normalizations on background pairs only."""
    train = {k: v[~test] for k, v in maps.items()}
    b = base[~test]
    supported = train['global'] >= 0.
    mass = np.where(supported, b, 0.).sum(axis=0)
    available = (maps['global'][test] >= 0.) & (mass > 0.)
    for name, keys, fit in models(obs[~test], b, train):
        pred = base[test] * fit.factors([maps[k][test] for k in keys])
        np.testing.assert_array_equal(pred[~available], base[test][~available])
        value = pred.sum(axis=1)
        kind = 'matched_' + name
        frame = out.assign(baseline=label, adjustment=kind, ECNany2spe=value, ECSany2spe=syn)
        frame['omegaCany2spe'] = common.omega(out.OCNany2spe, out.OCSany2spe, value, syn, tolerance)
        slopes = {k: 0. for k in maps}
        for term, beta in zip(keys, fit.beta, strict=True):
            slopes[term] += beta
        yield frame, dict(baseline=label, adjustment=kind, **slopes, total=fit.beta.sum(),
                          training_sites=(mass > 0.).sum(), focal_cells=available.sum(),
                          supported_n=base[test][available].sum())


def describe(block, raw, order):
    """Use the same pair order and raw support across all predictors of one estimator."""
    label, kind = block[['baseline', 'adjustment']].iloc[0]
    same = ['branch_id_1', 'branch_id_2', 'dist_bl', 'quartile', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe']
    np.testing.assert_array_equal(block[same], raw[same])
    n, s, e, f = block[COUNTS].to_numpy().T
    original = raw.ECNany2spe.to_numpy()
    np.testing.assert_array_equal(e > 0., original > 0.)
    band = block.quartile.to_numpy() - 1
    sums = np.stack([np.bincount(band, weights=v, minlength=4) for v in [n, s, e, f]])
    synonym = 'codon_ECS' if label == 'codon' else 'ECSany2spe'
    counts = pd.DataFrame({'OCNany2spe': n, 'OCSany2spe': s, synonym: f, label: original,
                           label + ':value': e, label + ':value:allocation': 0.})
    stats = score(counts, band, label, 'value')
    q = [stats[k] for k in ['q1', 'q2', 'q3', 'q4']]
    logs = np.log(q, where=np.array(q) > 0., out=np.full(4, np.nan))
    result = dict(baseline=label, adjustment=kind, pairs=len(block), bands=np.unique(band).size,
                  min_count=sums.min(), **{k: stats[k] for k in ['q1', 'q2', 'q3', 'q4', 'count_gain', 'odds_gain']},
                  log_ratio=logs[0] - logs[-1], profile_rms=np.std(logs))
    for axis, x in order.items():
        fit = offset_fit(x, n, s, e, f)
        for key in ['active', 'impossible', 'zero_support', 'empty']:
            result[key] = fit[key]
        for key in ['status', 'intercept', 'slope', 'gain', 'residual']:
            result[axis + '_' + key] = fit[key]
    return result


def comparisons(names):
    for name in names:
        if name != 'none':
            yield name, 'none'
    for prefix in ['', 'damped_']:
        for kind in ['pair_', 'site_']:
            base = prefix + kind
            yield base + 'VA', prefix + 'global'
            if base + 'VAP' in names:
                for control in [base + 'VA', base + 'VAS', prefix + 'global']:
                    yield base + 'VAP', control
    if 'matched_global' in names:
        for kind in ['contact', 'twice', 'combined', 'capped', 'fixed']:
            yield 'matched_' + kind, 'matched_global'
        yield 'matched_global', 'global'
        yield 'matched_combined', 'matched_twice'
        for alternative in ['sequence', 'shuffle']:
            yield 'matched_contact', 'matched_' + alternative
            for kind in ['matched_combined', 'matched_capped', 'matched_fixed']:
                yield kind, kind + '_' + alternative


def changes(table):
    for label, group in table.groupby('baseline', sort=False):
        rows = group.set_index('adjustment')
        for model, control in comparisons(rows.index):
            a, b = rows.loc[model], rows.loc[control]
            result = dict(baseline=label, adjustment=model, control=control)
            for key in ['log_ratio', 'profile_rms', 'rank_slope', 'path_slope', 'rank_gain', 'path_gain']:
                result[key + '_reduction'] = abs(b[key]) - abs(a[key])
            for key in ['count_gain', 'odds_gain']:
                result[key] = a[key] - b[key]
            yield result


def diagnostics(pairs, edges, extra):
    result, warnings = {}, []
    groups = [pairs]
    if extra:
        frames, estimates = zip(*extra, strict=True)
        result[CONTACTS] = edges
        result[MATCHED] = pd.concat(frames, ignore_index=True)
        result[COEFFICIENTS] = pd.DataFrame(estimates)
        groups.append(result[MATCHED])
        if (result[COEFFICIENTS].supported_n == 0.).any():
            warnings.append('At least one matched model has no supported focal N mass.')
    rows = []
    for _, group in pd.concat(groups, ignore_index=True).groupby('baseline', sort=False):
        raw = group[group.adjustment == 'none']
        order = axes(raw.dist_bl)
        rows.extend(describe(frame, raw, order) for _, frame in group.groupby('adjustment', sort=False))
    table = pd.DataFrame(rows)
    result[SUMMARY] = table
    result[EFFECTS] = pd.DataFrame(changes(table))
    if (table[['rank_status', 'path_status']] != 'ok').any().any():
        warnings.append('Some distance slopes are undefined. Inspect rank_status and path_status in distance.tsv.')
    if (table.min_count < 1.).any():
        warnings.append('Some distance comparisons have a band count below one. Check min_count in distance.tsv.')
    return result, warnings
