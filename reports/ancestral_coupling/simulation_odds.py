"""Score conditional N/S calibration on independent reconstructed panels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from apply_model import BASES
from odds import PROPOSALS, STEPS, mixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from panel_score import START, bounds, frequencies, load_block, measures, paired_shifts, weighted_mean
from scores import log_change

MODELS = ['target', 'none', 'contact', 'global', *['odds_' + name for name in STEPS]]
COMPARISONS = [('odds_contact', 'none'), ('odds_contact', 'contact'), ('odds_global', 'none'),
               ('odds_global', 'global'), ('odds_global+contact', 'odds_global'),
               ('odds_global+contact', 'odds_global+sequence'), ('odds_global+contact', 'odds_global+shuffle')]
METRICS = ['level', 'contrast', 'count', 'odds']


def evaluate(raw, base, family):
    """Collapse predictions over focal edges only, retaining whole quartiles."""
    test = raw['test']
    n, s, ref, syn = [raw[k] for k in ['obs_n', 'obs_s', base, 'codon_ecs' if base == 'codon' else 'ecs']]
    prefix = '' if family == 'decay' else base + ':'
    proposals = {k: raw[prefix + k] for k in PROPOSALS}
    values, fitted = mixtures(ref, proposals, syn, ~test, n, s)
    candidates = {'none': ref, 'contact': proposals['contact'], 'global': proposals['global'],
                  **{'odds_' + k: v for k, v in values.items()}}
    d = raw['distance'][test]
    band = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    _, true_n, true_s, generated = raw['truth'].T
    n, s, ref, syn = (v[test] for v in [n, s, ref, syn])

    def bins(*columns):
        return np.stack([np.bincount(band, weights=v, minlength=4) for v in columns], axis=-1)

    counts = [bins(generated, true_s, true_n, true_s)]
    scores = [(np.nan, np.nan)]
    for name in MODELS[1:]:
        pred = candidates[name][test]
        counts.append(bins(n, s, pred, syn))
        change = log_change(n, pred, ref)
        count = (change - (pred - ref).sum()) / n.sum() if n.sum() else np.nan
        odds = ((change - log_change(n + s, pred + syn, ref + syn)) / n.sum()
                if n.sum() and not ((s > 0) & (syn == 0)).any() else np.nan)
        scores.append((count, odds))
    return np.stack(counts), np.array(scores), fitted


def summarize_effects(cube, scores, weights):
    """All four gains point in the favorable direction."""
    log_values = measures(cube)[..., :2]
    errors = np.abs(log_values - log_values[:, :1])
    metrics = np.concatenate([-errors, scores], axis=-1)
    for first, second in COMPARISONS:
        a, b = (metrics[:, MODELS.index(name)] for name in [first, second])
        deltas = a - b
        changes = weighted_mean(weights, deltas)
        for j, name in enumerate(METRICS):
            valid = np.isfinite(deltas[:, j])
            lo, hi = bounds(changes[:, j])
            sign = -1 if j < 2 else 1
            yield dict(candidate=first, control=second, metric=name, valid=valid.sum(),
                       undefined=(~valid).sum(), gain=changes[0, j], low=lo, high=hi,
                       candidate_mean=sign * a[valid, j].mean() if valid.any() else np.nan,
                       control_mean=sign * b[valid, j].mean() if valid.any() else np.nan)


def summarize(folder, out):
    config = json.loads((folder / 'panel.json').read_text())
    extended = 'starts' in config
    contrasts = [('N_moment', 'decay')]
    if extended:
        contrasts.extend((base, 'bounded') for base in BASES)
    rng = np.random.default_rng(39217 if extended else 75121)
    effects, shifts, coefficients = [], [], []
    for name in config['names']:
        n, cases = config['seeds'], config['scenarios']
        weights = frequencies(n, rng, 5000)
        start = config['starts'][name] if extended else START[name] + config['offset']
        entries = defaultdict(list)
        for seed in range(start, start + n):
            data = load_block(folder, name, cases, seed, config['model'])
            for case, raw in data.items():
                if extended and str(raw['source']) != config['source']:
                    raise ValueError('Inconsistent panel source.')
                for base, family in contrasts:
                    cube, scores, fits = evaluate(raw, base, family)
                    entries[base, family, case].append((cube, scores))
                    for key, fit in fits.items():
                        coefficients.append(dict(dataset=name, scenario=case, baseline=base, proposal=family,
                                                 step=key, weight=fit.value, status=fit.status))
        for base, family in contrasts:
            pooled = {}
            group = dict(dataset=name, baseline=base, proposal=family)
            for case in cases:
                cube, scores = [np.stack(arrays) for arrays in zip(*entries[base, family, case], strict=True)]
                subset = summarize_effects(cube, scores, weights)
                effects.extend(dict(**group, scenario=case, **row) for row in subset)
                aggregate = (weights @ cube.reshape(n, -1)).reshape(-1, *cube.shape[1:])
                pooled[case] = measures(aggregate)[..., :2].copy()
            shifts.extend(dict(**group, **row) for row in paired_shifts(pooled, methods=MODELS))
        print(name, n, 'complete blocks checked', flush=True)
    grouped = pd.DataFrame(coefficients).groupby(['dataset', 'scenario', 'baseline', 'proposal', 'step'])
    diagnostics = grouped.weight.agg(['size', 'mean', 'median']).join(grouped.status.value_counts().unstack(fill_value=0))
    out.mkdir()
    for name, table in [('effects', pd.DataFrame(effects)), ('shifts', pd.DataFrame(shifts)),
                        ('weights', diagnostics.reset_index())]:
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summarize(args.panel, args.output)
