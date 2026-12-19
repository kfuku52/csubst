"""Recompute distance diagnostics from the published pair counts and coordinates."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.spatial.distance import pdist

from focal import BASES, KEY
from audit_output import COUNTS, check, divide, indexed, number, rows
from focal_distance import COEFFICIENTS, CONTACTS, EFFECTS, MATCHED, METHOD, SUMMARY, comparisons

GROUP = ['baseline', 'adjustment']
TERMS = ['global', 'contact', 'sequence', 'shuffle']
MODELS = ['global', 'twice', *TERMS[1:], *[name + suffix for name in ['combined', 'capped', 'fixed']
                                           for suffix in ['', '_sequence', '_shuffle']]]


def files(info):
    if info.get('distance_diagnostics') != METHOD:
        raise ValueError('Unknown distance diagnostic.')
    return {SUMMARY, EFFECTS} | ({MATCHED, COEFFICIENTS, CONTACTS} if info['structure']['coordinates'] else set())


def check_structure(root, info):
    xyz = pd.read_table(root / 'mapping.tsv', converters={k: float for k in ['ca_x', 'ca_y', 'ca_z']})
    distance = pdist(xyz[['ca_x', 'ca_y', 'ca_z']])
    present = distance <= 8.
    i, j = np.triu_indices(len(xyz), k=1)
    expected = np.column_stack([xyz.site.to_numpy()[k[present]] for k in (i, j)])
    contacts = pd.read_table(root / CONTACTS)
    np.testing.assert_array_equal(contacts[['site_a', 'site_b']], expected)
    np.testing.assert_allclose(contacts.angstrom, distance[present], rtol=1.e-12, atol=1.e-14)
    nonlocal_count = (contacts.site_b - contacts.site_a > 2).sum()
    if not nonlocal_count or nonlocal_count != info['structure']['nonlocal_contacts']:
        raise ValueError('Incorrect number of nonlocal contacts.')
    params = indexed(rows(root / COEFFICIENTS), GROUP)
    if set(params) != {(base, 'matched_' + kind) for base in BASES for kind in MODELS}:
        raise ValueError('Wrong set of matched controls.')
    for (base, name), record in params.items():
        name = name.removeprefix('matched_')
        limit = math.log(100.)
        active = {'global'}
        if name in TERMS:
            active = {name}
        if name.startswith(('fixed', 'combined', 'capped')):
            active.add(name.partition('_')[2] or 'contact')
        for key in TERMS:
            value = number(record[key])
            if not 0. <= value <= limit * (2 if name == 'twice' else 1) + 1.e-12 or (key not in active and value):
                raise ValueError('Unexpected matched coefficient.')
        check(record, 'total', sum(number(record[k]) for k in TERMS))
        if name.startswith('fixed'):
            check(record, 'total', number(params[base, 'matched_global']['total']))
        if name.startswith('capped') and number(record['total']) > limit + 1.e-12:
            raise ValueError('Shared limit exceeded.')
        sites, cells = int(record['training_sites']), int(record['focal_cells'])
        if not (0 <= sites <= info['structure']['sites'] and 0 <= cells <= sites * info['focal_pairs']
                and 0. <= number(record['supported_n']) < math.inf):
            raise ValueError('Invalid matched support.')
    return set(params)


def slope(row, key, distances, n, s, e, f):
    """Check the two score equations, the intercept-only likelihood and degenerate cases."""
    empty = (n + s == 0.)
    fixed = (e == 0.) | (f == 0.)
    bad = ((n > 0.) & (e == 0.)) | ((s > 0.) & (f == 0.))
    good = ~(empty | fixed)
    for field, mask in [('active', good), ('impossible', bad), ('zero_support', fixed), ('empty', empty)]:
        check(row, field, mask.sum())
    mass = n.sum()
    x, n, s, e, f = (v[good] for v in [distances, n, s, e, f])
    status = 'ok'
    if bad.any():
        status = 'impossible'
    elif not len(x):
        status = 'no_information'
    elif not (n.any() and s.any()):
        status = 'missing_channel'
    elif np.ptp(x) == 0.:
        status = 'no_spread'
    elif x[n > 0.].max() <= x[s > 0.].min() or x[n > 0.].min() >= x[s > 0.].max():
        status = 'separation'
    prefix = key + '_'
    if row[prefix + 'status'] != status:
        raise ValueError('Incorrect slope status.')
    if status != 'ok':
        for field in ['slope', 'intercept', 'gain', 'residual']:
            check(row, prefix + field, np.nan)
        return
    off = np.log(e) - np.log(f)
    eta = off + number(row[prefix + 'intercept']) + number(row[prefix + 'slope']) * x
    residual = n * expit(-eta) - s * expit(eta)
    err = max(abs(residual.sum()), abs(residual @ x)) / min(n.sum(), s.sum())
    if not err <= 1.e-9:
        raise ValueError('Incorrect distance slope.')
    check(row, prefix + 'residual', err)

    def total(t):
        return n @ expit(-off - t) - s @ expit(off + t)

    def loss(z):
        return n @ np.logaddexp(0., -z) + s @ np.logaddexp(0., z)

    null = off + brentq(total, -2000., 2000., xtol=1.e-13)
    check(row, prefix + 'gain', (loss(null) - loss(eta)) / mass)


def check_profile(row, block, raw, tolerance):
    immutable = [*KEY, 'dist_bl', 'quartile', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe']
    np.testing.assert_array_equal(block[immutable], raw[immutable])
    data = block[COUNTS].to_numpy()
    if not np.isfinite(data).all() or (data < 0.).any():
        raise ValueError('Invalid diagnostic counts.')
    n, s, e, f = data.T
    base = raw.ECNany2spe.to_numpy()
    np.testing.assert_array_equal(e > 0., base > 0.)
    check(row, 'pairs', len(block))
    check(row, 'bands', block.quartile.nunique())
    if row['adjustment'].startswith('matched_'):
        for values, omega in zip(data, block.omegaCany2spe, strict=True):
            a, b, c, d = values
            check({'omega': omega}, 'omega', divide(divide(a, c, tolerance), divide(b, d, tolerance), tolerance))
    q, minimum = [], np.inf
    for band in range(1, 5):
        a, b, c, d = [math.fsum(v) for v in data[block.quartile == band].T]
        minimum = min(minimum, a, b, c, d)
        q.append((a / c) / (b / d) if min(b, c, d) > 0. else np.nan)
        check(row, 'q' + str(band), q[-1])
    check(row, 'min_count', minimum)
    logs = [math.log(t) if t > 0 else np.nan for t in q]
    check(row, 'log_ratio', logs[0] - logs[-1])
    check(row, 'profile_rms', np.std(logs))
    observed = n > 0.
    count = odds = np.nan
    if observed.any() and (e[observed] > 0.).all():
        change = n[observed] @ np.log(e[observed] / base[observed])
        count = (change - (e - base).sum()) / n.sum()
        if not ((s > 0.) & (f == 0.)).any():
            any_obs = n + s > 0.
            offsets = np.log((e + f)[any_obs] / (base + f)[any_obs])
            odds = (change - (n + s)[any_obs] @ offsets) / n.sum()
    check(row, 'count_gain', count)
    check(row, 'odds_gain', odds)
    d = block.dist_bl.to_numpy()
    _, inv, sizes = np.unique(d, return_inverse=True, return_counts=True)
    rank = (np.cumsum(sizes) - .5 * sizes)[inv] / len(d) - .5
    slope(row, 'rank', rank, n, s, e, f)
    slope(row, 'path', (d - d.mean()) / d.std() if np.ptp(d) else np.zeros_like(d), n, s, e, f)


def audit(root, info, ordinary):
    profiles = indexed(rows(root / SUMMARY), GROUP)
    effects = indexed(rows(root / EFFECTS), [*GROUP, 'control'])
    expected = set(ordinary)
    inputs = ['pairs.tsv.gz']
    if info['structure']['coordinates']:
        expected.update(check_structure(root, info))
        inputs.append(MATCHED)
    values = {name: float for name in [*COUNTS, 'dist_bl']}
    values['omegaCany2spe'] = number
    frames = [pd.read_table(root / path, converters=values) for path in inputs]
    groups = dict(tuple(pd.concat(frames, ignore_index=True).groupby(GROUP)))
    if set(groups) != expected or set(profiles) != expected:
        raise ValueError('Missing diagnostic profile.')
    for key, block in groups.items():
        check_profile(profiles[key], block, groups[key[0], 'none'], info['float_tolerance'])
    for base in BASES:
        names = [kind for label, kind in profiles if label == base]
        for model, control in comparisons(names):
            row = effects.pop((base, model, control))
            for field in ['log_ratio', 'profile_rms', 'rank_slope', 'path_slope', 'rank_gain', 'path_gain',
                          'count_gain', 'odds_gain']:
                a, b = (number(profiles[base, name][field]) for name in [model, control])
                if field in ['count_gain', 'odds_gain']:
                    check(row, field, a - b)
                else:
                    check(row, field + '_reduction', abs(b) - abs(a))
    if effects:
        raise ValueError('Unexpected distance comparisons.')


def independent(root, dest, cb, primary, obs, parent, train, test):
    """Use the panel's original contact map, individual site sums and a first-order check."""
    from calibration import features
    original = pd.read_table(root / 'contacts.tsv')
    exported = pd.read_table(dest / CONTACTS)
    np.testing.assert_array_equal(original[['site_a', 'site_b']], exported[['site_a', 'site_b']])
    maps = features(parent, cb[KEY].to_numpy(), original)
    fitted = pd.read_table(dest / COEFFICIENTS).set_index(GROUP)
    pairs = pd.read_table(dest / MATCHED, converters={k: float for k in COUNTS})
    limit = math.log(100.)
    maximum, gap = 0., 0.
    same = cb.loc[test].set_index(KEY).index
    for (label, kind), row in fitted.iterrows():
        name = kind.removeprefix('matched_')
        if name in TERMS:
            keys = [name]
        elif name == 'twice':
            keys = ['global']
        else:
            keys = ['global', name.partition('_')[2] or 'contact']
        beta = row[keys].to_numpy(float)
        b = primary[label]
        value = b[test].copy()
        gradient, mass = np.zeros_like(beta), 0.
        for i in range(b.shape[1]):
            use = maps['global'][:, i] >= 0.
            idx = train & use
            if not b[idx, i].sum():
                continue
            x = np.column_stack([maps[k][:, i] for k in keys])
            weights = np.exp(-(x @ beta))
            norm = np.average(weights[idx], weights=b[idx, i])
            ok = use[test]
            value[ok, i] *= weights[test & use] / norm
            y = obs[idx, i]
            gradient += y @ x[idx] - y.sum() * np.average(x[idx], axis=0, weights=b[idx, i] * weights[idx])
            mass += y.sum()
        if name.startswith('fixed'):
            best = gradient.min() * fitted.loc[(label, 'matched_global'), 'total']
        elif name.startswith('capped'):
            best = min(0., gradient.min()) * limit
        else:
            best = np.minimum(gradient, 0.).sum() * limit * (2 if name == 'twice' else 1)
        if mass:
            gap = max(gap, (gradient @ beta - best) / mass)
        projected = value.sum(axis=1)
        saved = pairs[(pairs.baseline == label) & (pairs.adjustment == kind)].set_index(KEY).loc[same]
        np.testing.assert_allclose(saved.ECNany2spe, projected, rtol=1.e-10, atol=1.e-13)
        maximum = max(maximum, np.max(np.abs(saved.ECNany2spe - projected)))
    if gap > 1.e-6:
        raise ValueError(f'Conditional slope has a feasible improvement of up to {gap}.')
    print(len(fitted), 'independent matched fits, maximum N difference', maximum, 'maximum first-order gap', gap)
