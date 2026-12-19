"""Compare fixed-budget reduced-alphabet predictors on held-out clade pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from class_inputs import BASES, COHORTS, MODELS, SWAPS, load, read, reference, signature, version
from distance_inputs import BANDS, CHECK
from distance_trend import axes, offset_fit
from evaluate_margins import COLUMNS, compare, score

TESTS = [('fixed6', name) for name in ['global', 'fixed20', 'linear6', 'random6', 'other6', 'letters6']]
TESTS.extend([('fixed20', 'global'), ('six_contact', 'raw'), ('six_contact', 'contact'),
              ('six_global', 'raw'), ('six_global', 'global'), ('both6', 'six_global'), ('both6', 'fixed6')])
LOSS = ['abs_log_ratio', 'profile_rms', 'rank_absolute', 'path_absolute', 'rank_gain', 'path_gain']
METRICS = [*LOSS, 'count_gain', 'odds_gain', 'allocation_gain']


def profiles(original, label, base, estimates):
    distance = original['dist_bl']
    band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)
    order = axes(distance)
    data = pd.DataFrame({k: original[k] for k in COLUMNS})
    data[label] = base
    syn = original['codon_ECS' if label == 'codon' else 'ECSany2spe']
    for model, (value, allocation) in estimates.items():
        data[label + ':value'] = value
        data[label + ':value:allocation'] = allocation
        stats = score(data, band, label, 'value')
        stats['model'] = model
        q = np.array([stats[key] for key in BANDS])
        stats['profile_rms'] = np.std(np.log(q, where=q > 0., out=np.full_like(q, np.nan)))
        for axis, x in order.items():
            result = offset_fit(x, original['OCNany2spe'], original['OCSany2spe'], value, syn)
            for key in ['status', 'slope', 'absolute', 'gain']:
                stats[axis + '_' + key] = result[key]
        yield stats


def describe(original, estimates, panel, gene):
    for label in BASES:
        values = {name: (estimates[label][i], estimates[label + '/location'][i]) for i, name in enumerate(MODELS)}
        for k, stats in enumerate(profiles(original, label, estimates[label][0], values)):
            strength, local = estimates[label + '/slopes'][k].T
            ok = strength > 0.
            fraction = np.mean(local[ok] / strength[ok]) if ok.any() and stats['model'] in SWAPS else np.nan
            yield dict(panel=panel, dataset=gene, **stats, folds=len(strength), zero_slope=(~ok).sum(),
                       positive_replacement=(local > 0.).sum(), mean_slope=strength.mean(),
                       mean_replacement=local.mean(), fraction=fraction)


def evaluate(panel, table, expected, bands, genes):
    index = ['dataset', 'baseline', 'model']
    full = pd.MultiIndex.from_product([genes, BASES, MODELS])
    if len(table) != len(full) or set(table.set_index(index).index) != set(full):
        raise ValueError('Missing or duplicate predictions.')
    known = table[table.model.isin(['raw', 'global', 'contact'])].set_index(index)
    columns = [*CHECK, 'allocation_gain', 'profile_rms']
    np.testing.assert_allclose(known[columns], expected.set_index(index).loc[known.index, columns],
                               atol=1.e-10, rtol=1.e-8, equal_nan=True)
    for label in BASES:
        rows = table[table.baseline == label]
        raw = bands[bands.baseline == label].groupby('dataset')
        minima = raw[['observed_n', 'observed_s', 'expected_n', 'expected_s']].min().min(axis=1).loc[genes]
        for floor in [0, 1]:
            selected = minima.index[minima >= floor].tolist()
            if selected:
                for row in compare(rows, selected, TESTS, METRICS, losses=LOSS):
                    yield dict(panel=panel, baseline=label, floor=floor, eligible=len(selected), **row)
            else:
                for model, control in TESTS:
                    for metric in METRICS:
                        yield dict(panel=panel, baseline=label, floor=floor, eligible=0, valid=0, wins=0,
                                   undefined=0, model=model, control=control, metric=metric)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('distances', type=Path)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--panels', choices=COHORTS, nargs='+', default=COHORTS)
    cli.add_argument('--audit-available', action='store_true', help='Validate partial inputs without publishing results.')
    args = cli.parse_args()
    current, source = version(), signature()
    records, effects = [], []
    for panel in args.panels:
        expected, bands = reference(panel)
        genes = sorted(expected.dataset.unique())
        results = []
        for gene in genes:
            path = args.inputs / panel / (gene + '.npz')
            if not path.exists() and args.audit_available:
                continue
            folder = args.distances / ('distance-' + panel)
            original = load(folder / path.name, panel, gene, source, expected)
            predictions = read(path, original, panel, gene, current)
            results.extend(describe(original, predictions, panel, gene))
        if not results:
            if not args.audit_available:
                raise ValueError('Missing gene predictions.')
            continue
        table = pd.DataFrame(results)
        available = sorted(table.dataset.unique())
        effects.extend(evaluate(panel, table, expected, bands, available if args.audit_available else genes))
        records.append(table)
        print(panel, len(available), 'genes checked', flush=True)
    if not records:
        raise ValueError('No class predictions.')
    if args.audit_available:
        return
    args.out.mkdir()
    for name, frame in [('genes', pd.concat(records, ignore_index=True)), ('effects', pd.DataFrame(effects))]:
        frame.to_csv(args.out / ('class_' + name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.17g')
        print(name, len(frame), 'rows')


if __name__ == '__main__':
    main()
