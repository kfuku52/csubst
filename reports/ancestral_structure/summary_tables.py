"""Reconcile all five cohorts for the overview and reproduce paired effects from gene records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_margins import BASES, COMP, HERE, INDEX, METRICS, TERMS, compare
from overview import BANDS, COMMON, FIELDS, PANELS as ORIGINAL
from support import verify

PANELS = ['enzymes', 'replication', 'validation', 'taxa', 'outside']
MATCHED = ['raw', 'contact', 'global', 'combined', 'capped', 'twice']
FULL = [kind + '_' + term for kind in ['pair', 'site'] for term in TERMS]
TESTS = [('contact', 'raw'), ('global', 'raw'), ('combined', 'raw'), ('combined', 'global'),
         ('capped', 'global'), ('twice', 'global'), ('combined', 'twice'), ('contact', 'global'),
         ('all_global', 'raw'), ('all_global', 'global')]
for kind in ['pair_', 'site_']:
    TESTS.extend([(kind + 'VA', 'all_global'), (kind + 'VAP', kind + 'VA'),
                  (kind + 'VAP', kind + 'VAS'), (kind + 'VAP', 'all_global')])


def aligned(panel, matched, unmasked, bands):
    old = matched[matched.panel == panel].copy()
    new = unmasked[unmasked.panel == panel].copy()
    if panel not in ORIGINAL:
        old = old[old.model.isin(['none', 'matched', 'contact', 'combined', 'capped', 'twice'])].copy()
        old['model'] = old.model.replace({'none': 'raw', 'matched': 'global'})
    old = old[old.model.isin(MATCHED)]
    raw = new[new.model == 'none'].set_index(INDEX).sort_index()
    main = old[old.model == 'raw'].set_index(INDEX).sort_index()
    pd.testing.assert_index_equal(main.index, raw.index)
    fields = [*COMMON, 'expected_n', *BANDS, *METRICS]
    np.testing.assert_allclose(raw[fields], main[fields], rtol=1.e-9, atol=1.e-10, equal_nan=True)
    extra = new[new.model.isin(['global', *FULL])].copy()
    extra['model'] = extra.model.replace({'global': 'all_global'})
    columns = [*FIELDS, 'panel', 'profile_rms']
    frame = pd.concat([df[columns] for df in (old, extra)], ignore_index=True)
    genes = sorted(frame.dataset.unique())
    expected = pd.MultiIndex.from_product([[panel], BASES, genes, [*MATCHED, 'all_global', *FULL]])
    keys = [*INDEX, 'model']
    if frame.duplicated(keys).any() or set(frame.set_index(keys).index) != set(expected):
        raise ValueError('Incomplete matched and all-position comparisons.')
    for field in COMMON:
        groups = frame.groupby(INDEX)[field]
        np.testing.assert_allclose(groups.min(), groups.max(), rtol=1.e-9, atol=1.e-12)
    subset = bands[bands.panel == panel]
    for base in BASES:
        verify(subset[subset.baseline == base], new[new.baseline == base], genes)
    return frame


def restore_odds(profiles):
    """Fill only the scores lost when two positive S expectations printed as zero."""
    index = [*INDEX, 'model']
    missing = profiles.odds_gain.isna() & (profiles.panel == 'enzymes')
    keys = pd.MultiIndex.from_frame(profiles.loc[missing, index])
    recovered = pd.read_table(HERE / 'precision_controls.tsv').set_index(index)
    if not recovered.index.is_unique or not keys.is_unique or set(keys) != set(recovered.index):
        raise ValueError('Precision records must match the undefined enzyme controls exactly.')
    support = recovered[['observed_s', 'expected_s']].to_numpy()
    if not np.isfinite(recovered.odds_gain).all() or not np.isfinite(support).all() or (support <= 0.).any():
        raise ValueError('Invalid recovered support.')
    profiles.loc[missing, 'odds_gain'] = recovered.loc[keys, 'odds_gain'].to_numpy()


def sources(panels, *, unrounded=True):
    original = pd.read_table(HERE / 'profiles.tsv')
    if unrounded and 'enzymes' in panels:
        restore_odds(original)
    full = pd.read_table(COMP / 'shrink_genes.tsv')
    bands = pd.read_table(HERE / 'bands.tsv')
    if 'outside' in panels:
        outside = pd.read_table(HERE.parent / 'ancestral_replication/nonmammals/genes.tsv').assign(panel='outside')
        original = pd.concat([original, outside], ignore_index=True)
    if 'validation' in panels:
        extra = pd.read_table(HERE / 'varying_genes.tsv')
        extra = extra[extra.panel == 'validation']
        original = pd.concat([original, extra], ignore_index=True)
        full = pd.concat([full, extra], ignore_index=True)
        bands = pd.concat([bands, pd.read_table(HERE / 'varying_bands.tsv')], ignore_index=True)
    data = pd.concat([aligned(panel, original, full, bands) for panel in panels], ignore_index=True)
    return data, bands[bands.panel.isin(panels)]


def summarize(data, location):
    for (panel, label), group in data.groupby(['panel', 'baseline']):
        genes = sorted(group.dataset.unique())
        for row in compare(group, genes, TESTS, [*METRICS, 'allocation_gain']):
            yield dict(panel=panel, baseline=label, **row)
        gain = location[(location.panel == panel) & (location.baseline == label) & (location.band == 'all')]
        if sorted(gain.dataset) != genes:
            raise ValueError('Missing conditional site scores.')
        tidy = gain.melt(id_vars=['dataset'], value_vars=TERMS, var_name='model', value_name='allocation_gain')
        tidy['model'] = 'conditional_' + tidy.model
        tests = [('conditional_VAP', 'conditional_' + k) for k in ['VA', 'VAS']]
        for row in compare(tidy, genes, tests, ['allocation_gain']):
            yield dict(panel=panel, baseline=label, **row)


def floors(data, bands, location):
    """Apply a common raw band-count filter across models, separately by gene panel and baseline."""
    columns = ['observed_n', 'observed_s', 'expected_n', 'expected_s']
    minima = bands.groupby(INDEX)[columns].min().min(axis=1)
    for floor in [1, 5]:
        for panel in data.panel.unique():
            for base in BASES:
                local = minima.loc[panel, base]
                kept = local[local >= floor].index
                eligible = data[(data.panel == panel) & (data.baseline == base) & data.dataset.isin(kept)]
                selected = location[location.dataset.isin(kept)]
                if len(kept):
                    for item in summarize(eligible, selected):
                        yield dict(floor=floor, **item)
                else:
                    for model, control in [*TESTS, ('conditional_VAP', 'conditional_VA'),
                                           ('conditional_VAP', 'conditional_VAS')]:
                        metrics = ['allocation_gain'] if model.startswith('conditional_') else [*METRICS, 'allocation_gain']
                        for metric in metrics:
                            yield dict(floor=floor, panel=panel, baseline=base, model=model, control=control,
                                       metric=metric, valid=0, undefined=0, wins=0)


def check_summary(effects, original, *, location=False):
    if location:
        original = original[(original.subset == 'all') & (original.metric == 'all')].copy()
        original['metric'] = 'allocation_gain'
        for col in ['model', 'control']:
            original[col] = 'conditional_' + original[col]
    idx = ['panel', 'baseline', 'model', 'control', 'metric']
    old, new = [v.set_index(idx) for v in [original, effects]]
    if not old.index.is_unique or not new.index.is_unique:
        raise ValueError('Repeated comparisons.')
    keep = old.index.intersection(new.index)
    if not len(keep):
        raise ValueError('Missing previous controls.')
    for col in ['gain', 'low', 'high', 'before', 'after']:
        np.testing.assert_allclose(old.loc[keep, col], new.loc[keep, col], atol=1.e-9, rtol=1.e-8, equal_nan=True)
    print(len(keep), 'previous comparisons verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--floors', type=Path)
    parser.add_argument('--margins', type=Path, default=HERE)
    parser.add_argument('--panels', nargs='+', choices=PANELS, default=PANELS)
    args = parser.parse_args()
    data, bands = sources(args.panels)
    location = pd.read_table(args.margins / 'margin_sites.tsv')
    result = pd.DataFrame(summarize(data, location))
    archived = [p for p in ORIGINAL if p in args.panels]
    if archived:
        previous = pd.read_table(HERE / 'effects.tsv')
        previous = previous[~previous.model.str.startswith('pair_')]
        if 'enzymes' in archived:
            historical, _ = sources(archived, unrounded=False)
            check_summary(pd.DataFrame(summarize(historical, location)), previous)
        check_summary(result, previous[previous.undefined == 0])
    check_summary(result, pd.read_table(args.margins / 'margin_effects.tsv'), location=True)
    result.to_csv(args.out, sep='\t', index=False, float_format='%.10g', na_rep='NA', mode='x')
    if args.floors:
        filtered = pd.DataFrame(floors(data, bands, location))
        if len(filtered) != 2 * len(result):
            raise ValueError('Incomplete sparse-count assessment.')
        filtered.to_csv(args.floors, sep='\t', index=False, float_format='%.10g', na_rep='NA', mode='x')
    raw = data[(data.model == 'raw') & (data.baseline == BASES[0])]
    print(len(result), 'effects,', raw.dataset.nunique(), 'gene names,', len(raw), 'fits,', raw.pairs.sum(), 'pairs.')
