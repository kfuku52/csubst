"""Evaluate the reserved sample with the same losses, scores and eligibility as earlier proteins."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from confirm_predictions import BASES, MODELS, PANEL, REGISTRY, TERMS
from check_trend_tables import numeric
from evaluate_classes import LOSS, METRICS, TESTS as CLASS_TESTS
from evaluate_margins import PLACES, compare
from summary_tables import TESTS as PRIOR_TESTS
from support import verify

TESTS = list(dict.fromkeys([*PRIOR_TESTS, *CLASS_TESTS]))
SITE_TESTS = [('VAP', 'VA'), ('VAP', 'VAS')]


def read_inputs(root):
    tables = [pd.read_table(root / (name + '.tsv'), converters={key: numeric for key in columns})
              for name, columns in [('genes', METRICS), ('bands', []), ('sites', TERMS)]]
    quality = pd.read_table(REGISTRY / 'quality.tsv')
    manifest = pd.read_table(REGISTRY / 'manifest.tsv')
    gene = manifest[manifest.status == 'included']
    if (gene.gene.duplicated().any() or quality.gene.duplicated().any() or
            sorted(quality.gene) != sorted(gene.gene)):
        raise ValueError('The selection and likelihood audit disagree.')
    audit = quality.set_index('gene').loc[gene.gene]
    np.testing.assert_array_equal(audit[['sites', 'taxa']], gene[['sites', 'taxa']])
    np.testing.assert_array_equal(audit.seed, 747101 + gene.index)
    return (*tables, quality)


def validate(data, bands, sites, genes):
    for frame, field, levels in [(data, 'model', MODELS), (bands, 'quartile', range(1, 5)),
                                 (sites, 'band', PLACES[:-1])]:
        actual = frame.set_index(['panel', 'dataset', 'baseline', field]).index
        wanted = pd.MultiIndex.from_product([[PANEL], genes, BASES, levels])
        if not actual.is_unique or set(actual) != set(wanted):
            raise ValueError('Incomplete predictions for ' + field)
    for axis in ['rank', 'path']:
        ok = data[axis + '_status'] == 'ok'
        slope = data[axis + '_slope']
        np.testing.assert_array_equal(ok, np.isfinite(slope))
        np.testing.assert_array_equal(ok, np.isfinite(data[axis + '_gain']))
        np.testing.assert_allclose(slope.abs(), data[axis + '_absolute'], equal_nan=True)
    for key in ['pairs', 'observed_n', 'observed_s', 'expected_s', 'zero_n', 'zero_s', 'impossible_n', 'impossible_s']:
        if not data.groupby(['dataset', 'baseline'])[key].nunique().eq(1).all():
            raise ValueError('Inconsistent support for ' + key)
    # Site allocation is a separate score conditional on the *raw* totals.
    region = sites[sites.band != 'all'].copy()
    region['quartile'] = region.band.str[1:].astype(int)
    idx = ['dataset', 'baseline', 'quartile']
    np.testing.assert_allclose(region.set_index(idx).sort_index().observed_n,
                               bands.set_index(idx).sort_index().observed_n)
    if not (np.isfinite(sites[TERMS]).to_numpy() == (sites.observed_n.to_numpy() > 0.)[:, None]).all():
        raise ValueError('Site scores require positive observed N.')
    whole = sites[sites.band == 'all'].set_index(idx[:2]).sort_index()
    summed = region.groupby(idx[:2]).observed_n.sum()
    np.testing.assert_allclose(summed, whole.observed_n)
    for term in TERMS:
        region['weighted'] = region[term] * region.observed_n
        np.testing.assert_allclose(region.groupby(idx[:2]).weighted.sum() / summed, whole[term],
                                   rtol=1.e-10, atol=1.e-12, equal_nan=True)


def comparisons(frame, selected, tests, metrics):
    if selected:
        yield from compare(frame, selected, tests, metrics, losses=LOSS)
    else:
        for model, control in tests:
            for metric in metrics:
                yield dict(metric=metric, model=model, control=control, valid=0, undefined=0, wins=0,
                           gain=np.nan, low=np.nan, high=np.nan, before=np.nan, after=np.nan)


def summarize(data, bands, sites, quality):
    genes = sorted(quality.gene)
    validate(data, bands, sites, genes)
    clean = sorted(quality.loc[(quality.nonfinite == 0) & (quality.warning_lines == 0), 'gene'])
    for label in BASES:
        frame = data[data.baseline == label]
        anchor = frame[frame.model == 'raw'].assign(model='none')
        minima = verify(bands[bands.baseline == label], anchor, genes)
        subsets = {'all': genes, 'floor1': minima.index[minima >= 1.].tolist()}
        if len(clean) != len(genes):
            subsets['clean'] = clean
        positions = sites[sites.baseline == label].melt(id_vars=['dataset', 'band'], value_vars=TERMS,
                                                       var_name='model')
        location = positions.pivot(index=['dataset', 'model'], columns='band', values='value').reset_index()
        location['near_minus_far'] = location.q1 - location.q4
        for subset, selected in subsets.items():
            meta = dict(panel=PANEL, baseline=label, subset=subset, eligible=len(selected))
            for row in comparisons(frame, selected, TESTS, METRICS):
                yield dict(**meta, outcome='pair', **row)
            for row in comparisons(location, selected, SITE_TESTS, PLACES):
                yield dict(**meta, outcome='conditional', **row)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    tables = read_inputs(args.directory)
    effects = pd.DataFrame(summarize(*tables))
    effects.to_csv(args.out, sep='\t', index=False, na_rep='NA', float_format='%.17g', mode='x')
    print(len(tables[-1]), 'genes,', len(tables[0]), 'profiles,', len(effects), 'effects')


if __name__ == '__main__':
    main()
