"""Global per-gene fits and paired distance diagnostics. No CLI changes."""
import argparse
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from csubst import output_stat
from projections import choose, context, dense, distances, each_context, ledger, overlap, profiles

CAP = np.log(100.)
DEST_STATS = ('any2any', 'any2spe', 'any2dif')
ATOMS = output_stat.ATOMIC_OUTPUT_STATS


def correct(y, e, x, fixed=None):
    """Solve the one-dimensional score equation with the original coefficient bounds."""
    ok = x >= 0
    base = np.where(ok, e, 0.)
    mass = base.sum(axis=0)
    obs = np.where(ok & (mass > 0), y, 0.)
    site = obs.sum(axis=0)
    moment = np.einsum('ij,ij->', obs, x)
    z = np.empty_like(base)

    def score(beta):
        np.multiply(x, -beta, out=z)
        np.exp(z, out=z)
        z[:] *= base
        den = z.sum(axis=0)
        v = np.divide(site, den, out=np.zeros_like(site), where=den > 0)
        return moment - np.einsum('ij,ij,j->', z, x, v)

    if fixed is not None:
        beta = fixed
    elif site.sum() == 0 or score(0.) >= 0.:
        beta = 0.
    elif score(CAP) <= 0.:
        beta = CAP
    else:
        beta = brentq(score, 0., CAP, xtol=1e-9)
    if not beta:
        return beta, e.sum(axis=1)
    score(beta)
    den = z.sum(axis=0)
    z *= np.divide(mass, den, out=np.ones_like(mass), where=den > 0)
    np.copyto(z, e, where=~ok)
    np.testing.assert_allclose(z.sum(axis=0), e.sum(axis=0), rtol=1e-10, atol=1e-100)
    return beta, z.sum(axis=1)


def component(base, stat):
    """Return the raw cells and count materially negative sites and combination totals."""
    if stat in base:
        return base[stat], 0, 0
    terms = {
        'any2dif': ('any2any', 'any2spe'), 'dif2any': ('any2any', 'spe2any'),
        'spe2dif': ('spe2any', 'spe2spe'), 'dif2spe': ('any2spe', 'spe2spe'),
        'dif2dif': ('any2any', 'spe2any', 'any2spe', 'spe2spe'),
    }[stat]
    a, b, *rest = (base[key] for key in terms)
    diff = a - b
    if rest:
        diff -= rest[0]
        diff += rest[1]
    scale = np.maximum(a, b)
    for v in rest:
        np.maximum(scale, v, out=scale)
    tol = 256 * np.finfo(float).eps
    bad = int(np.count_nonzero(diff < -tol * scale))
    rows = int(np.count_nonzero(diff.sum(axis=1) < -tol * scale.sum(axis=1)))
    if not bad:
        np.maximum(diff, 0., out=diff)
    return diff, bad, rows


def mapping(method):
    if method == 'empirical_all':
        return {'any2any': DEST_STATS[1:], 'any2spe': ('any2spe',), 'any2dif': ('any2dif',)}
    return {s: tuple(a for a, w in zip(ATOMS, weights, strict=True) if w)
            for s, weights in output_stat.STAT_TO_ATOMIC_WEIGHTS.items()}


def metrics(group, counts, corrected):
    def bands(a):
        return np.bincount(group, weights=a, minlength=4)
    on, os, en, es = map(bands, counts)
    result = dict(on=on.sum(), os=os.sum(), en=en.sum(), es=es.sum(),
                  min_mass=min(v.min() for v in (on, os, en, es)))
    if result['min_mass'] > 0.:
        for name, expected in [('raw', en), *[(key, bands(v)) for key, v in corrected.items()]]:
            np.testing.assert_allclose(expected.sum(), en.sum(), rtol=1e-10, atol=1e-100)
            logq = np.log(on) - np.log(os) - np.log(expected) + np.log(es)
            result[name] = logq[0] - logq[-1]
            result[name+'_sd'] = logq.std()
    return result


def compare(observed, reference, method, x, path, slopes):
    group = np.searchsorted(np.quantile(path, [.25, .5, .75]), path)
    direct, rows, counts, transferred = {}, {}, {}, {}
    mapping_stats = mapping(method)
    for stat in mapping_stats:
        y, s, e, t = [component(source[ch], stat) for source in (observed, reference) for ch in 'NS']
        if y[1] or s[1] or (method != 'each' and (e[1] or t[1])):
            raise ArithmeticError(f'Incoherent cells for {method} {stat}')
        rows[stat] = dict(method=method, stat=stat, bad_n=e[1], bad_s=t[1], rows_n=e[2], rows_s=t[2])
        if e[1] or t[1]:
            continue
        beta, direct[stat] = correct(y[0], e[0], x)
        rows[stat]['beta'] = beta
        key = method, stat
        if key in slopes:
            transferred[stat] = correct(y[0], e[0], x, slopes[key])[1]
        counts[stat] = [v[0].sum(axis=1) for v in (y, s, e, t)]
    for stat, atoms in mapping_stats.items():
        if stat not in direct:
            continue
        adjusted = {'direct': direct[stat]}
        if stat in transferred:
            adjusted['pair'] = transferred[stat]
        if all(a in direct for a in atoms):
            coherent = sum(direct[a] for a in atoms)
            adjusted['joined'] = coherent
            rows[stat]['disagreement'] = np.abs(direct[stat]-coherent).sum() / max(coherent.sum(), 1e-300)
        if stat == 'any2any':
            larger = direct['any2spe'] > direct[stat] * (1. + 1e-10)
            rows[stat]['inversions'] = int(larger.sum())
            if 'any2dif' in direct:
                gap = direct[stat] - direct['any2spe'] - direct['any2dif']
                rows[stat]['split_error'] = np.abs(gap).sum() / max(direct[stat].sum(), 1e-300)
        rows[stat].update(metrics(group, counts[stat], adjusted))
    return list(rows.values())


def matches_only(ids, graph, totals, slopes):
    """Large any2spe jobs retain just three site matrices and the feature."""
    stat = 'any2spe'
    path = np.empty(len(ids))
    x = np.empty((len(ids), graph[1].shape[1]))
    for start in range(0, len(ids), 4096):
        part = slice(start, start+4096)
        x[part], path[part] = distances(ids[part], graph)
    group = np.searchsorted(np.quantile(path, [.25, .5, .75]), path)
    obs = totals.pop('observed')
    for method, table in totals.items():
        y, s, e, t = [a[ch][stat] for a in (obs, table) for ch in 'NS']
        beta, new = correct(y, e, x)
        adjusted = {'direct': new}
        if ids.shape[1] == 2:
            slopes[method] = beta
        elif method in slopes:
            adjusted['pair'] = correct(y, e, x, slopes[method])[1]
        result = metrics(group, [v.sum(axis=1) for v in (y, s, e, t)], adjusted)
        yield dict(method=method, stat=stat, beta=beta, **result)


def measure(root, arities, limit, seed, include_each, matches=False):
    g, cfg, data, rates, pairs = context(root)
    graph = ledger(pairs, data.aa_parent[data.aa_rows])
    each = each_context(g) if include_each else None
    draws = {k: choose(graph[0], k, limit, seed+k) for k in arities}
    totals = {k: {} for k in draws}
    for method, ch, stat, profile in profiles(g, cfg, data, rates, each):
        if matches and stat != 'any2spe':
            continue
        p = dense(profile, len(rates.n_rate))
        for k, ids in draws.items():
            table = totals[k].setdefault(method, {'N': {}, 'S': {}})
            if ch == 'S' and (matches or (not limit and not include_each)):
                # Only N is calibrated. For exhaustive jobs, retain sums of the
                # nested S projections, never site counts for the entire tree.
                v = np.empty((len(ids), 1))
                for start in range(0, len(ids), 4096):
                    part = slice(start, start+4096)
                    v[part, 0] = overlap(p, ids[part]).sum(axis=1)
                table[ch][stat] = v
            else:
                table[ch][stat] = overlap(p, ids)
    rows, slopes = [], {}
    for k, ids in draws.items():
        if matches:
            for rec in matches_only(ids, graph, totals.pop(k), slopes):
                rows.append(dict(gene=root.name, k=k, combos=len(ids), sites=graph[1].shape[1], **rec))
            continue
        x, path = distances(ids, graph)
        tables = totals.pop(k)
        obs = tables.pop('observed')
        for method, base in tables.items():
            for rec in compare(obs, base, method, x, path, slopes):
                if k == 2 and 'beta' in rec:
                    slopes[method, rec['stat']] = rec['beta']
                rows.append(dict(gene=root.name, k=k, combos=len(ids), sites=x.shape[1], **rec))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fit', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arity', type=int, nargs='+', default=list(range(2, 7)))
    parser.add_argument('--limit', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=441700)
    parser.add_argument('--each', action='store_true')
    parser.add_argument('--matches', action='store_true', help='Run only direct any2spe and its pair control.')
    args = parser.parse_args()
    root, out = args.fit.resolve(), args.output.resolve()
    with TemporaryDirectory() as tmp, chdir(tmp):
        results = measure(root, args.arity, args.limit, args.seed, args.each, args.matches)
        results.to_csv(out, sep='\t', index=False, mode='x', float_format='%.12g')
