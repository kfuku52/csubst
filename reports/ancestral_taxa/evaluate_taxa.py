"""Compare paired improvements over the same genes, fitted on two disjoint sets of tips."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predict import BASES, FIXED, HERE, MODELS, PANELS
from distance_profile import QUARTILES, bounds, dispersion, frequencies, weighted_mean
from evaluate_slopes import CONTRASTS as SLOPES
from slopes import SCHEMES, TERMS
from standard import CONTRASTS

REGULAR = [(a, b) for a, b in CONTRASTS if {a, b}.issubset(MODELS)] + [('decay_global+contact', 'none')]
for kind in ['bounded', 'decay']:
    REGULAR.extend([('odds_' + kind + '_global', 'none'),
                    ('odds_' + kind + '_global+contact', 'odds_' + kind + '_global')])
LOCAL = [(a, 'none') for a in FIXED] + [('raw', 'swap'), ('background', 'background_swap'),
                                        ('centered', 'centered_swap'), ('background', 'raw')]
TRANSFER = [('from_mammals', 'none'), ('from_mammals', 'from_mammals_swap'),
            ('from_mammals', 'background'), ('from_mammals_swap', 'none')]
SETS = dict(non_sister=REGULAR, at_least_one=REGULAR, slopes=SLOPES, sites=LOCAL)
SLOPE_MODELS = ['global', 'twice', *[s + '_' + t for t in TERMS for s in SCHEMES]]
METRICS = ['count_gain', 'allocation_gain', 'odds_gain', 'abs_log_ratio', 'profile_rms']
LOSS = ['abs_log_ratio', 'profile_rms']
OBS = ['pairs', 'observed_n', 'observed_s', 'expected_s']


def validate(data, audit, genes, *, panels=PANELS):
    keys = ['panel', 'subset', 'baseline', 'model', 'dataset']
    if data.duplicated(keys).any() or audit.duplicated(['panel', 'dataset']).any():
        raise ValueError('Duplicate gene entry.')
    if set(data.panel) != set(panels) or set(data.subset) != set(SETS) or set(data.baseline) != set(BASES):
        raise ValueError('Unexpected evaluation settings.')
    by_gene = audit.set_index(['panel', 'dataset'])
    expected = pd.MultiIndex.from_product([panels, genes])
    if set(by_gene.index) != set(expected) or by_gene.raw_conflicts.ne(0).any():
        raise ValueError('Incomplete diagnostics or positive S where the model predicts zero.')
    if data[['impossible_n', 'impossible_s']].ne(0).any().any():
        raise ValueError('Positive counts with zero support.')
    for p in panels:
        sizes = by_gene.loc[p].loc[genes]
        site_models = dict(none=0., **FIXED)
        if p == 'other':
            site_models.update(from_mammals=-4., from_mammals_swap=-4.)
        for base in BASES:
            part = data[(data.panel == p) & (data.baseline == base)]
            for subset, models in [('non_sister', MODELS), ('at_least_one', MODELS),
                                   ('slopes', SLOPE_MODELS), ('sites', site_models)]:
                group = part.loc[part.subset == subset].set_index(['model', 'dataset'])
                if set(group.index) != set(pd.MultiIndex.from_product([models, genes])):
                    raise ValueError(f'Incomplete models for {p} {base} {subset}')
                pairs = sizes.at_least_one if subset == 'at_least_one' else sizes.pairs - sizes.sisters
                first = group.loc[next(iter(models))].loc[genes]
                np.testing.assert_array_equal(first.pairs, pairs)
                for model in models:
                    found = group.loc[model].loc[genes]
                    np.testing.assert_array_equal(found[OBS], first[OBS])
                    if subset == 'sites':
                        np.testing.assert_array_equal(found.gamma, site_models[model])
                        np.testing.assert_allclose(found.expected_n, first.expected_n, rtol=1.e-12)
            # The signed terms are applied to the global prediction. Their
            # scores use a different reference but their initial levels agree.
            index = part.set_index(['subset', 'model', 'dataset']).sort_index()
            ref = index.loc['non_sister', 'decay_global', :]
            columns = [*OBS, 'expected_n', *QUARTILES]
            for key in [('sites', 'none'), ('slopes', 'global')]:
                np.testing.assert_allclose(index.loc[key][columns], ref[columns], rtol=1.e-9, atol=1.e-12)


def profiles(data):
    w = data[QUARTILES].to_numpy(float)
    logs = np.log(w, out=np.full_like(w, np.nan), where=w > 0.)
    return data.assign(profile_rms=dispersion(logs)[:, 0])


def effects(values, weights):
    """Share each draw across panels and subtract within genes before averaging."""
    differences = dict(values)
    if all(p in values for p in PANELS):
        differences['other_minus_mammals'] = values['other'] - values['mammals']
    for name, v in differences.items():
        means = weighted_mean(weights, v)
        for i, metric in enumerate(METRICS):
            active = np.isfinite(v[:, i])
            low, high = bounds(means[:, i])
            eligible = v[active, i]
            yield dict(panel=name, metric=metric, genes=len(eligible), undefined=len(v) - len(eligible),
                       wins=(eligible > 0.).sum(), ties=(eligible == 0.).sum(), mean=means[0, i],
                       low=low, high=high, median=np.median(eligible) if len(eligible) else np.nan)


def compare(data, genes, draws=10000, *, panels=PANELS):
    weights = frequencies(len(genes), np.random.default_rng(91183), draws)
    table = {k: t.set_index('dataset').loc[genes, METRICS].to_numpy()
             for k, t in data.groupby(['panel', 'subset', 'baseline', 'model'])}
    sign = np.array([-1. if m in LOSS else 1. for m in METRICS])
    for subset, comparisons in SETS.items():
        for base in BASES:
            transfer = TRANSFER if subset == 'sites' and 'other' in panels else []
            for candidate, control in comparisons + transfer:
                applicable = ['other'] if candidate.startswith('from_mammals') else panels
                diff = {}
                for p in applicable:
                    a = table[p, subset, base, candidate]
                    b = table[p, subset, base, control]
                    diff[p] = (a - b) * sign
                for stats in effects(diff, weights):
                    if candidate.startswith('odds_') and stats['metric'] == 'allocation_gain':
                        continue
                    yield dict(subset=subset, baseline=base, candidate=candidate, control=control, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--quality', type=Path, help='Also repeat after excluding problematic nonmammalian fits')
    args = parser.parse_args()
    panel = pd.read_table(HERE / 'manifest.tsv')
    genes = sorted(panel.loc[panel.status == 'included', 'gene'])
    data = profiles(pd.read_table(args.root / 'genes.tsv'))
    audit = pd.read_table(args.root / 'diagnostics.tsv')
    validate(data, audit, genes)
    contrasts = pd.DataFrame(compare(data, genes))
    tables = dict(genes=data, diagnostics=audit, contrasts=contrasts)
    if args.quality:
        quality = pd.read_table(args.quality)
        if sorted(quality.gene) != genes:
            raise ValueError('Unexpected set of quality checks.')
        use = quality[['warning_lines', 'nonfinite']].eq(0).all(axis=1)
        keep = sorted(quality.loc[use, 'gene'])
        if not keep:
            raise ValueError('No unaffected fits for sensitivity check.')
        reduced = data[data.dataset.isin(keep)]
        subset = pd.DataFrame(compare(reduced, keep))
        tables['sensitivity'] = subset[subset.panel == 'other']
    args.out.mkdir()
    for name, frame in tables.items():
        frame.to_csv(args.out / (name + '.tsv'), sep='\t', na_rep='NA', index=False, float_format='%.10g')
        print(name, len(frame), 'rows')


if __name__ == '__main__':
    main()
