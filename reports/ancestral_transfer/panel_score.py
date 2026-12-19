"""Evaluate matched four-count estimates, preserving exact zeros and pairing entire seed blocks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BETA = ['contact', 'within_contact', 'sequence', 'shuffle', 'global', 'global_all',
        'global_block', 'tree', 'global_contact']
METHODS = ['target', 'true_endpoints', 'true_expectations', 'codon', 'empirical_all', 'N', 'N_moment',
           *BETA, 'intercept', *['scaled_' + k for k in BETA]]
INDEX = {key: i for i, key in enumerate(METHODS)}
METRICS = ['level', 'contrast', 'q1', 'q2', 'q3', 'q4']
PAIRS = [('signal', 'drift'), ('signal', 'rates'), ('contact_signal', 'contact'),
         ('contact_uniform', 'contact'), ('drift', 'rates')]
START = {'PEPC': 110001, 'PGK': 120001}


def log_omega(counts):
    """Last dimension is observed N, observed S, expected N, expected S."""
    logged = np.log(counts, out=np.full_like(counts, np.nan, dtype=float), where=counts > 0)
    return logged @ np.array([1., -1., -1., 1.])


def measures(counts):
    levels = log_omega(counts.sum(axis=-2))
    bands = log_omega(counts)
    return np.concatenate([levels[..., None], (bands[..., 0] - bands[..., 3])[..., None], bands], axis=-1)


def weighted_mean(weights, values):
    valid = np.isfinite(values)
    totals = weights @ valid.astype(float)
    return np.divide(weights @ np.where(valid, values, 0.), totals,
                     out=np.full_like(totals, np.nan), where=totals > 0)


def frequencies(n, rng, draws):
    sample = rng.integers(n, size=(draws, n))
    weights = np.zeros((draws + 1, n))
    weights[0] = 1.
    np.add.at(weights, (np.arange(1, draws + 1)[:, None], sample), 1.)
    return weights


def bounds(values):
    good = values[1:][np.isfinite(values[1:])]
    return np.quantile(good, [.025, .975]) if len(good) else (np.nan, np.nan)


def summarize_one(raw, generating_bands=False):
    """Collapse pairs within quartiles, with no filtering on counts or ωC."""
    test = raw['test']
    d, null_n, null_s, gen_n = raw['truth'].T
    if not generating_bands:
        d = raw['distance'][test]
    band = np.searchsorted(np.quantile(d, [.25, .50, .75]), d)
    # Columns can be repeated across methods, keeping four sums together.
    def totals(*arrays):
        return np.stack([np.bincount(band, weights=a, minlength=4) for a in arrays], axis=-1)

    n, s = raw['obs_n'][test], raw['obs_s'][test]
    syn = raw['ecs'][test]
    background = np.array([raw[k][~test].sum() for k in ['obs_n', 'obs_s', 'N_moment', 'ecs']])
    scale = np.exp(log_omega(background))
    if background[0] == 0 and (background[1:] > 0).all():
        # The multiplicative control is exactly zero and its log is undefined.
        scale = 0.
    direct_n, direct_s = raw['actual'].T
    counts = {
        'target': totals(gen_n, null_s, null_n, null_s),
        'true_endpoints': totals(direct_n, direct_s, null_n, null_s),
        'true_expectations': totals(n, s, null_n, null_s),
        'codon': totals(n, s, raw['codon'][test], raw['codon_ecs'][test]),
    }
    for name in ['empirical_all', 'N', 'N_moment', *BETA]:
        e = raw[name][test]
        counts[name] = totals(n, s, e, syn)
        if name in ['N_moment', *BETA]:
            scaled = 'intercept' if name == 'N_moment' else 'scaled_' + name
            counts[scaled] = totals(n, s, e * scale, syn)
    return np.stack([counts[k] for k in METHODS]), np.bincount(band, minlength=4), scale


def accuracy(cube, weights, *, methods=METHODS):
    """Observed per-replicate errors and paired changes in mean absolute error."""
    per_rep = measures(cube)
    target = per_rep[:, methods.index('target')]
    errors = per_rep - target[:, None]
    baseline = errors[:, methods.index('N_moment')]
    summed = (weights @ cube.reshape(len(cube), -1)).reshape(-1, *cube.shape[1:])
    pooled = measures(summed)
    pooled_estimate = pooled[0]
    aggregated = []
    for k, name in enumerate(methods):
        signed = errors[:, k]
        paired = np.abs(signed) - np.abs(baseline)
        boot = weighted_mean(weights, paired)
        for j, measure in enumerate(METRICS):
            good = np.isfinite(signed[:, j])
            valid = signed[good, j]
            mean, mae, rmse = (valid.mean(), np.abs(valid).mean(), np.sqrt(np.mean(valid**2))) if len(valid) else (
                np.nan, np.nan, np.nan)
            low, high = bounds(boot[:, j])
            plow, phigh = bounds(pooled[:, k, j])
            aggregated.append(dict(method=name, measure=measure, replicates=len(cube),
                                   undefined=len(cube) - len(valid), paired_n=np.isfinite(paired[:, j]).sum(),
                                   bias=mean, mae=mae, rmse=rmse, delta_mae=boot[0, j], low=low, high=high,
                                   pooled_log=pooled_estimate[k, j], pooled_lo=plow, pooled_hi=phigh,
                                   target_log=pooled_estimate[methods.index('target'), j]))
    return aggregated, pooled[:, :, :2].copy()


def paired_shifts(pooled, *, methods=METHODS):
    """Compute changes in pooled log level and log contrast using the same bootstrap samples."""
    rows = []
    for alternative, reference in PAIRS:
        if alternative not in pooled or reference not in pooled:
            continue
        delta = pooled[alternative] - pooled[reference]
        for k, method in enumerate(methods):
            for j, metric in enumerate(METRICS[:2]):
                change = delta[:, k, j]
                target = delta[:, methods.index('target'), j]
                lo, hi = bounds(change)
                # Recovery is defined for a positive excess on the level scale.
                recovery = np.full_like(change, np.nan)
                if j == 0 and target[0] > 1.e-12:
                    np.divide(np.expm1(change), np.expm1(target), out=recovery, where=target > 1.e-12)
                rl, rh = bounds(recovery)
                rows.append(dict(alternative=alternative, reference=reference, method=method, measure=metric,
                                 target=target[0], change=change[0], low=lo, high=hi, recovery=recovery[0],
                                 recovery_low=rl, recovery_high=rh))
    return rows


def load_block(directory, name, scenarios, seed, model):
    data = {}
    for case in scenarios:
        with np.load(directory / name / f'{seed}-{case}.npz', allow_pickle=False) as blob:
            row = dict(blob)
        assert int(row['seed']) == seed and str(row['scenario']) == case and str(row['model']) == model
        if data:
            first = next(iter(data.values()))
            np.testing.assert_array_equal(row['pairs'], first['pairs'])
            np.testing.assert_array_equal(row['test'], first['test'])
            np.testing.assert_array_equal(row['truth'][:, 0], first['truth'][:, 0])
        data[case] = row
    if 'signal' in data and 'drift' in data:
        for key in ['focal_hash', 'actual']:
            np.testing.assert_array_equal(data['signal'][key], data['drift'][key])
    return data


def summarize(directory, out, draws=5000):
    settings = json.loads((directory / 'panel.json').read_text())
    out.mkdir()
    tables = {'accuracy': [], 'ablation': [], 'diagnostics': [], 'slopes': [], 'shifts': []}
    rng = np.random.default_rng(75121)
    for name in settings['names']:
        cases = settings['scenarios']
        n = settings['seeds']
        start = START[name] + settings['offset']
        seeds = range(start, start + n)
        weights = frequencies(n, rng, draws)
        sampled = {(case, ref): [] for case in cases for ref in ['fitted', 'generating']}
        for seed in seeds:
            for case, raw in load_block(directory, name, cases, seed, settings['model']).items():
                for ref in ['fitted', 'generating']:
                    counts, sizes, scale = summarize_one(raw, ref == 'generating')
                    sampled[case, ref].append(counts)
                    if ref == 'generating':
                        continue
                    checks = counts[INDEX['N_moment']]
                    columns = dict(dataset=name, scenario=case, seed=seed)
                    tables['diagnostics'].append(dict(**columns, intercept=scale, weight=float(raw['weight']),
                                                      min_band=sizes.min(), max_band=sizes.max(),
                                                      min_n=checks[:, 0].min(), min_s=checks[:, 1].min(),
                                                      total_n=checks[:, 0].sum(), total_s=checks[:, 1].sum()))
                    tables['slopes'].append(dict(**columns, **{k: raw['beta_' + k][0] for k in BETA},
                                                 second=raw['beta_global_contact'][1]))
        for ref, table in [('fitted', 'accuracy'), ('generating', 'ablation')]:
            pooled = {}
            for case in cases:
                rows, pooled[case] = accuracy(np.stack(sampled[case, ref]), weights)
                tables[table].extend(dict(dataset=name, scenario=case, **row) for row in rows)
            tables['shifts'].extend(dict(dataset=name, distance=ref, **row) for row in paired_shifts(pooled))
        print('Checked', name, n, 'complete seed blocks', flush=True)
    for key, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(out / (key + '.tsv'), index=False, sep='\t',
                                      na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--draws', type=int, default=5000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    summarize(args.directory, args.out, args.draws)
