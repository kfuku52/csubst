"""Matched +R4 accuracy, posterior count recovery and calibration outcomes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from apply_model import BASES, METHODS as ADJUSTMENTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from panel_score import (METHODS as DECAY, accuracy, bounds, frequencies, load_block, measures,
                         paired_shifts, summarize_one, weighted_mean)

METHODS = [*DECAY, 'N_internal', *[base + ':' + m for base in BASES for m in ADJUSTMENTS]]


def collapse(raw, generating):
    counts, _, _ = summarize_one(raw, generating)
    select = raw['test']
    d = raw['truth'][:, 0] if generating else raw['distance'][select]
    bins = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    additions = []
    for name in METHODS[len(DECAY):]:
        template = 'codon' if name.startswith('codon:') else 'N_moment'
        block = counts[DECAY.index(template)].copy()
        block[:, 2] = np.bincount(bins, weights=raw[name][select], minlength=4)
        additions.append(block)
    result = np.concatenate([counts, np.stack(additions)])
    np.testing.assert_allclose(result[METHODS.index('intercept')], result[METHODS.index('N_moment:intercept')],
                               rtol=1.e-10, atol=1.e-13)
    return result


def paired_errors(cube, weights):
    values = measures(cube)[:, :, :2]
    errors = np.abs(values - values[:, :1])
    for base in BASES:
        contact = base + ':contact'
        other = [base] + [base + ':' + c for c in ADJUSTMENTS if c != 'contact']
        if base == 'N_moment':
            other.extend(['contact', 'global', 'scaled_contact'])
        for control in other:
            difference = errors[:, METHODS.index(contact)] - errors[:, METHODS.index(control)]
            boot = weighted_mean(weights, difference)
            for j, metric in enumerate(['level', 'contrast']):
                low, high = bounds(boot[:, j])
                yield dict(baseline=base, control=control, measure=metric, paired=np.isfinite(difference[:, j]).sum(),
                           delta_mae=boot[0, j], low=low, high=high)


def scores(raw):
    test = raw['test']
    n = raw['obs_n'][test]
    for base in BASES:
        ref = raw[base][test]
        for method in ADJUSTMENTS:
            key = f'{base}:{method}'
            e = raw[key][test]
            valid = n > 0
            if (ref[valid] <= 0).any() or (e[valid] <= 0).any() or not np.isfinite(e).all():
                count = normalized = np.nan
            else:
                log = n[valid] @ np.log(e[valid] / ref[valid])
                count = log - (e - ref).sum()
                normalized = log - n.sum() * np.log(e.sum() / ref.sum()) if min(ref.sum(), e.sum()) > 0 else np.nan
            yield dict(baseline=base, model=method, mass=n.sum(), count_gain=count, normalized_gain=normalized,
                       allocation_gain=float(raw['allocation/' + key]), scale=float(raw['scale/' + base]),
                       coefficient=float(raw.get('lambda/' + key, np.nan)),
                       status=str(raw.get('status/' + key, 'intercept')))


def paired_scores(rows, weights):
    frame = pd.DataFrame(rows)
    for base, part in frame.groupby('baseline'):
        by_method = {name: g.reset_index(drop=True) for name, g in part.groupby('model')}
        contact = by_method['contact']
        for name in ['none', *[k for k in ADJUSTMENTS if k != 'contact']]:
            for metric in ['count_gain', 'normalized_gain', 'allocation_gain']:
                value = contact[metric].to_numpy()
                if name != 'none':
                    value = value - by_method[name][metric].to_numpy()
                ok = np.isfinite(value)
                mass = weights @ np.where(ok, contact.mass.to_numpy(), 0.)
                change = np.divide(weights @ np.where(ok, value, 0.), mass,
                                   out=np.full_like(mass, np.nan), where=mass > 0)
                lo, hi = bounds(change)
                yield dict(baseline=base, control=name, measure=metric, paired=ok.sum(),
                           gain=change[0], low=lo, high=hi)


def summarize(directory, out, draws=5000):
    config = json.loads((directory / 'panel.json').read_text())
    out.mkdir()
    tables = {k: [] for k in ('accuracy', 'generating', 'errors', 'shifts', 'effects', 'scores')}
    rng = np.random.default_rng(39217)
    for name in config['names']:
        start = config['starts'][name]
        n = config['seeds']
        weights = frequencies(n, rng, draws)
        cases = config['scenarios']
        cubes = {(c, gen): [] for c in cases for gen in [False, True]}
        gains = {c: [] for c in cases}
        for seed in range(start, start + n):
            data = load_block(directory, name, cases, seed, config['model'])
            for c, raw in data.items():
                if str(raw['source']) != config['source']:
                    raise ValueError('Unexpected fit identity.')
                for gen in [False, True]:
                    cubes[c, gen].append(collapse(raw, gen))
                for row in scores(raw):
                    gains[c].append(row)
                    tables['effects'].append(dict(dataset=name, scenario=c, seed=seed, **row))
        for c in cases:
            tables['scores'].extend(dict(dataset=name, scenario=c, **r) for r in paired_scores(gains[c], weights))
        for gen in [False, True]:
            kind = 'generating' if gen else 'fitted'
            pooled = {}
            for c in cases:
                cube = np.stack(cubes[c, gen])
                rows, pooled[c] = accuracy(cube, weights, methods=METHODS)
                key = 'generating' if gen else 'accuracy'
                tables[key].extend(dict(dataset=name, scenario=c, **r) for r in rows)
                tables['errors'].extend(dict(dataset=name, scenario=c, distance=kind, **r)
                                        for r in paired_errors(cube, weights))
            tables['shifts'].extend(dict(dataset=name, distance=kind, **r)
                                    for r in paired_shifts(pooled, methods=METHODS))
        print(name, n, 'blocks complete', flush=True)
    for key, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(out / f'{key}.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--draws', type=int, default=5000)
    args = parser.parse_args()
    summarize(args.directory, args.output, args.draws)
