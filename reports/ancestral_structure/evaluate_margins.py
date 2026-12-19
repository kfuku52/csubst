"""Evaluate branch-balanced estimates and fixed-pair site gains by distance band."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from branch_margins import redistribute
from margin_inputs import BASES, CANDIDATES, COLUMNS, COMP, HERE, PANELS, TERMS, read, sample, version
from scores import score
from distance_profile import QUARTILES, bounds, dispersion, frequencies, weighted_mean

LOSSES = ['abs_log_ratio', 'profile_rms']
METRICS = [*LOSSES, 'count_gain', 'odds_gain']
INDEX = ['panel', 'baseline', 'dataset']
NUMBERS = ['pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s', *QUARTILES, *METRICS]
PLACES = ['all', *QUARTILES, 'near_minus_far']
TESTS = []
for key in ['global', 'contact']:
    TESTS.extend([(key, 'raw'), ('fold_' + key, 'raw'), ('raw_' + key, 'raw'),
                  ('raw_' + key, 'fold_' + key)])
for prefix, anchor in [('', 'global'), ('global_', 'global'), ('raw_', 'raw'), ('fold_', 'raw')]:
    TESTS.extend([(prefix + 'VAP', other) for other in [prefix + 'VA', prefix + 'VAS', anchor]])
TESTS.extend([('global_VAP', 'VAP'), ('global_VA', 'VA'), ('raw_VAP', 'fold_VAP'),
              ('raw_VA', 'fold_VA'), ('raw_contact', 'raw_global')])


def locations(data, label, band):
    obs = data['OCNany2spe']
    totals = np.r_[obs.sum(), np.bincount(band, weights=obs, minlength=4)]
    result = {}
    for key in TERMS:
        change = data[label + '/site_' + key]
        gains = np.r_[change.sum(), np.bincount(band, weights=change, minlength=4)]
        values = np.divide(gains, totals, out=np.full(5, np.nan), where=totals > 0.)
        result[key] = np.r_[values, values[1] - values[-1]]
    return result


def analyze(data, panel, gene):
    base = {k: data[k] for k in COLUMNS}
    distance = base['dist_bl']
    band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)
    rows, sites, audits = [], [], []
    for label in BASES:
        meta = dict(panel=panel, baseline=label, dataset=gene)
        inputs = {'raw': data[label], **{k: data[label + '/' + k] for k in CANDIDATES}}
        output, stats = redistribute(data['pairs'], data['group'], inputs)
        for model, record in stats.items():
            audits.append(dict(**meta, model=model, **record))
        gain = locations(data, label, band)
        for i, place in enumerate(PLACES):
            sites.append(dict(**meta, band=place, **{k: v[i] for k, v in gain.items()}))
        for model, e in output.items():
            # The scores of interest here concern counts only.
            frame = pd.DataFrame({**base, label: data[label], label + ':' + model: e,
                                  label + ':' + model + ':allocation': 0.})
            values = score(frame, band, label, model)
            q = np.array([values[k] for k in QUARTILES])
            logs = np.log(q, out=np.full(4, np.nan), where=q > 0.)
            values['profile_rms'] = dispersion(logs)[0]
            rows.append(dict(**meta, model=model, **{k: values[k] for k in NUMBERS}))
    return rows, sites, audits


def verify(frame, sites, panel, genes):
    for table, keys in [(frame, [*INDEX, 'model']), (sites, [*INDEX, 'band'])]:
        target = pd.MultiIndex.from_product([[panel], BASES, genes, table[keys[-1]].unique()])
        actual = table.set_index(keys).index
        if not actual.is_unique or set(actual) != set(target):
            raise ValueError('Missing or duplicate scores.')
    positions = pd.read_table(HERE / 'varying_positions.tsv' if panel == 'validation'
                              else COMP / 'position_genes.tsv')
    check = positions[(positions.panel == panel) & (positions.metric == 'site_after_raw')]
    keys = ['VA', 'VAP']
    np.testing.assert_allclose(sites[sites.band == 'all'].set_index(INDEX)[keys].sort_index(),
                               check.set_index(INDEX)[keys].sort_index(), rtol=1.e-9, atol=1.e-12)
    if panel in ['outside', 'validation']:
        if panel == 'outside':
            previous = pd.read_table(HERE.parent / 'ancestral_replication/nonmammals/genes.tsv').assign(panel=panel)
        else:
            previous = pd.read_table(HERE / 'varying_genes.tsv')
        names = {'raw': 'none', 'contact': 'contact', 'global': 'matched'}
        if panel == 'outside':
            names.update({k: 'matched_pair_' + k for k in TERMS})
    else:
        previous = pd.read_table(HERE / 'profiles.tsv')
        names = {'raw': 'raw', 'contact': 'contact', 'global': 'global', **{k: 'pair_' + k for k in TERMS}}
    for current, old in names.items():
        a = frame[frame.model == current].set_index(INDEX).sort_index()
        b = previous[(previous.panel == panel) & (previous.model == old)].set_index(INDEX).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a[NUMBERS], b[NUMBERS], rtol=1.e-8, atol=1.e-11, equal_nan=True)
    bands = pd.read_table(HERE / ('varying_bands.tsv' if panel == 'validation' else 'bands.tsv'))
    fields = ['observed_n', 'observed_s', 'expected_n', 'expected_s']
    return bands[bands.panel == panel].groupby(INDEX)[fields].min().min(axis=1)


def compare(frame, genes, tests, metrics, *, losses=LOSSES):
    weights = frequencies(len(genes), np.random.default_rng(91183), 10000)
    series = {m: group.set_index('dataset').loc[genes, metrics].to_numpy() for m, group in frame.groupby('model')}
    for model, control in tests:
        a, b = series[model], series[control]
        diff = (a - b) * np.array([-1. if k in losses else 1. for k in metrics])
        estimates = weighted_mean(weights, diff)
        for j, metric in enumerate(metrics):
            good = np.isfinite(diff[:, j])
            low, high = bounds(estimates[:, j]) if good.sum() > 1 else (np.nan, np.nan)
            yield dict(metric=metric, model=model, control=control, valid=good.sum(), undefined=(~good).sum(),
                       wins=(diff[:, j] > 0.).sum(), gain=estimates[0, j], low=low, high=high,
                       before=b[good, j].mean() if good.any() else np.nan,
                       after=a[good, j].mean() if good.any() else np.nan)


def assessment(panel, frame, sites, genes):
    floor = verify(frame, sites, panel, genes)
    root = (HERE / 'validation' if panel == 'validation' else
            HERE.parent / ('ancestral_replication/nonmammals' if panel == 'outside' else 'ancestral_' + panel))
    quality = pd.read_table(root / 'quality.tsv')
    if sorted(quality.gene) != genes:
        raise ValueError('Unexpected gene identifiers in quality report.')
    clean = sorted(quality.loc[(quality.nonfinite == 0) & (quality.warning_lines == 0), 'gene'])
    for label in BASES:
        data = frame[frame.baseline == label]
        by_gene = sites[sites.baseline == label].melt(id_vars=['dataset', 'band'], value_vars=TERMS)
        location = by_gene.pivot(index=['dataset', 'variable'], columns='band', values='value').reset_index()
        location = location.rename(columns=dict(variable='model'))
        good = floor.loc[panel, label].loc[genes]
        subsets = {'all': genes, 'floor1': good[good >= 1.].index.tolist()}
        if len(clean) != len(genes):
            subsets['clean'] = clean
        for subset, selected in subsets.items():
            common = dict(panel=panel, baseline=label, subset=subset)
            for row in compare(data, selected, TESTS, METRICS):
                yield dict(**common, outcome='pair', **row)
            for row in compare(location, selected, [('VAP', 'VA'), ('VAP', 'VAS')], PLACES):
                yield dict(**common, outcome='site', **row)


def run(args):
    results = dict(genes=[], sites=[], audit=[], effects=[])
    signature = version()
    for panel in args.panels:
        genes, _ = sample(panel)
        source = args.root / ('margin-' + panel)
        groups = [analyze(read(source / (g + '.npz'), panel, g, signature), panel, g) for g in genes]
        frame, sites, audit = [pd.DataFrame(row for gene in block for row in gene)
                               for block in zip(*groups, strict=True)]
        effects = pd.DataFrame(assessment(panel, frame, sites, genes))
        for name, values in zip(results, [frame, sites, audit, effects], strict=True):
            results[name].append(values)
        print(panel, len(genes), 'verified, maximum relative residual', audit.max_residual.max(), flush=True)
    args.out.mkdir()
    for name, tables in results.items():
        pd.concat(tables, ignore_index=True).to_csv(args.out / ('margin_' + name + '.tsv'), sep='\t',
                                                   index=False, na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--panels', choices=PANELS, nargs='+', default=PANELS)
    run(cli.parse_args())
