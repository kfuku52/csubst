"""Score frozen exchange predictions and evaluate them on identical empirical and simulated splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_exchange import BASES, HERE, NAMES, inputs, load, sample
from exchanges import LIMITS, design, predict, statistics
from exchange_inputs import ARMS, FIRST, FITS, N, PANELS, attach, settings, signature, validate
from evaluate_margins import METRICS, NUMBERS, QUARTILES, compare, dispersion, score
from evaluate_shrink_refits import evaluate, metrics
from scores import log_change

TESTS = [('unit_G', 'raw'), ('unit_C', 'raw'), ('4_G', 'unit_G'), ('4_C', 'unit_C')]
for cap in LIMITS:
    prefix = f'{int(cap)}_'
    TESTS.extend((prefix + key, 'raw') for key in ['C', 'G', 'GC', 'G_VAP'])
    TESTS.extend((prefix + key, prefix + other) for key, other in [
        ('GC', 'G'), ('GC', 'GL'), ('GC', 'GR'), ('GC', 'C'), ('G', 'C'),
        ('G_VAP', 'G_VA'), ('G_VAP', 'G_VAS'), ('G_VAP', 'G')])


def estimates(data, label, group, weights):
    b, x = design(data, label)
    controls = dict(raw=np.zeros(len(NAMES)), unit_G=np.eye(len(NAMES))[0], unit_C=np.eye(len(NAMES))[1])
    coefficients = {**controls, **weights}
    output, error = predict(data['pairs'], group, b, x, coefficients)
    for cap in LIMITS:
        np.testing.assert_allclose(output[f'{int(cap)}_G'], output[f'{int(cap)}_GG'], rtol=1.e-11, atol=1.e-14)
    for values in output.values():
        np.testing.assert_allclose(values.sum(), b.sum(), rtol=1.e-12, atol=0.)
    return b, x, output, coefficients, error


def empirical(root, panel, gene):
    data = inputs(root, panel, gene)
    weights = load(gene if panel in ['enzymes', 'taxa'] else None)
    yield from empirical_scores(data, panel, gene, weights, estimates)


def empirical_scores(data, panel, gene, weights, projector):
    group = data['group']
    band = np.searchsorted(np.quantile(data['dist_bl'], [.25, .5, .75]), data['dist_bl'])
    y = data['OCNany2spe']
    for label in BASES:
        b, x, output, rules, error = projector(data, label, group, weights[label])
        unique, index = np.unique(np.stack(list(rules.values())), axis=0, return_inverse=True)
        n, mass, _, _, change = statistics(data['pairs'], group, y, b, x, unique.T)
        base = {col: data[col] for col in ['OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS']}
        for (method, e), i in zip(output.items(), index.ravel(), strict=True):
            values = pd.DataFrame({**base, label: b, label + ':' + method: e,
                                   label + ':' + method + ':allocation': 0.})
            row = score(values, band, label, method)
            q = np.array([row[k] for k in QUARTILES])
            row['profile_rms'] = dispersion(np.log(q, out=np.full(4, np.nan), where=q > 0.))[0]
            yield dict(panel=panel, dataset=gene, baseline=label, model=method, exchanges=n, mass=mass,
                       exchange_gain=change[i] / mass if mass else np.nan, max_residual=error,
                       **{key: row[key] for key in NUMBERS})


def verify(frame, panel):
    prior = pd.read_table(HERE / 'margin_genes.tsv')
    prior = prior[prior.panel == panel]
    keys = ['baseline', 'dataset']
    for current, old in [('raw', 'raw'), ('unit_G', 'raw_global'), ('unit_C', 'raw_contact')]:
        a = frame[frame.model == current].set_index(keys).sort_index()
        b = prior[prior.model == old].set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a[NUMBERS], b[NUMBERS], rtol=1.e-9, atol=1.e-11, equal_nan=True)
    if panel == 'enzymes':
        training = pd.read_table(HERE / 'exchange_training.tsv').set_index(keys).sort_index()
        np.testing.assert_array_equal(training.supported, a.exchanges)
        np.testing.assert_allclose(training.mass, a.mass, rtol=1.e-12, atol=0.)


def subsets(panel, label, genes):
    yield 'all', genes
    path = (HERE / 'validation' if panel == 'validation' else
            HERE.parent / ('ancestral_replication/nonmammals' if panel == 'outside' else 'ancestral_' + panel))
    flags = pd.read_table(path / 'quality.tsv')
    if sorted(flags.gene) != genes:
        raise ValueError('Quality table does not match gene panel.')
    clean = sorted(flags.loc[(flags.nonfinite == 0) & (flags.warning_lines == 0), 'gene'])
    if len(clean) != len(genes):
        yield 'clean', clean
    bands = pd.read_table(HERE / ('varying_bands.tsv' if panel == 'validation' else 'bands.tsv'))
    fields = ['observed_n', 'observed_s', 'expected_n', 'expected_s']
    floor = bands[(bands.panel == panel) & (bands.baseline == label)].groupby('dataset')[fields].min().min(axis=1)
    yield 'floor1', floor.loc[genes][floor.loc[genes] >= 1.].index.tolist()


def real(args):
    frames, effects = [], []
    for panel in args.panels:
        genes, _ = sample(panel)
        rows = []
        for gene in genes:
            rows.extend(empirical(args.root, panel, gene))
            print(panel, gene, 'exchange predictions reconstructed.', flush=True)
        frame = pd.DataFrame(rows)
        verify(frame, panel)
        frames.append(frame)
        for label in BASES:
            for name, selected in subsets(panel, label, genes):
                tests = compare(frame[frame.baseline == label], selected, TESTS, [*METRICS, 'exchange_gain'])
                effects.extend(dict(panel=panel, baseline=label, subset=name, **row) for row in tests)
    args.out.mkdir()
    for title, table in [('genes', pd.concat(frames)), ('effects', pd.DataFrame(effects))]:
        table.to_csv(args.out / ('exchange_' + title + '.tsv'), sep='\t', float_format='%.10g', na_rep='NA', index=False)
        print(title, len(table), 'rows')


def simulate(data, weights, *, projector=estimates):
    n, s, target = data['obs_n'], data['obs_s'], data['truth']
    group = np.zeros(len(n), dtype=int)
    for label in BASES:
        syn = data['codon_ecs' if label == 'codon' else 'ecs']
        for key in ['VA', 'VAP', 'VAS']:
            data[label + '/' + key] = data[label + '/pair_' + key]
        b, _, output, _, error = projector(data, label, group, weights[label])
        for order, distance in [('inferred', data['distance']), ('true', target[:, 0])]:
            band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)
            original = metrics(n, s, b, syn, target, band)
            for key, e in output.items():
                result = metrics(n, s, e, syn, target, band)
                np.testing.assert_allclose(result['level'], original['level'], rtol=1.e-12, atol=1.e-12, equal_nan=True)
                yield dict(baseline=label, model=key, distance=order, mass=n.sum(), max_residual=error,
                           count_gain=log_change(n, e, b) - (e - b).sum(), **result)


def replays(args, *, projector=estimates, weights=None):
    config, source = settings(), signature()
    if weights is None:
        weights = load()
    if json.loads((args.matched / 'panel.json').read_text()) != config:
        raise ValueError('Incompatible simulation settings.')
    for name, first in FIRST.items():
        for seed in range(first, first + N):
            focal = {}
            for arm in ARMS:
                previous = None
                for fit in FITS:
                    tag = f'{fit}-{seed}-{arm}'
                    path = args.extra / name / (tag + '.npz')
                    if args.audit_available and not path.is_file():
                        continue
                    with np.load(args.matched / name / path.name, allow_pickle=False) as z:
                        data = {k: z[k] for k in z}
                    validate(data, config['source'], fit, arm, seed)
                    details = dict(dataset=name, alignment=str(data['alignment']), tag=tag)
                    attach(path, source, details, data)
                    if previous is not None:
                        for key in ['alignment', 'focal', 'pairs', 'truth', 'actual', 'keep']:
                            np.testing.assert_array_equal(previous[key], data[key])
                    previous = data
                    focal[arm] = str(data['focal'])
                    for row in simulate(data, weights, projector=projector):
                        yield dict(dataset=name, seed=seed, fit=fit, arm=arm, **row)
            if 'signal' in focal and 'drift' in focal and focal['drift'] != focal['signal']:
                raise ValueError('Inconsistent focal tips.')


def trial_options(parser):
    parser.add_argument('matched', type=Path)
    parser.add_argument('extra', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit-available', action='store_true')
    action.add_argument('--out', type=Path)


def evaluate_replays(args, *, projector=estimates, weights=None, tests=TESTS):
    table = pd.DataFrame(replays(args, projector=projector, weights=weights))
    if not len(table):
        raise ValueError('No exchange replays found.')
    columns = ['dataset', 'seed', 'fit', 'arm', 'baseline', 'distance', 'model']
    models = {name for pair in tests for name in pair}
    if table.duplicated(columns).any() or not models.issubset(table.model.unique()):
        raise ValueError('Repeated or missing exchange models.')
    expected = len(BASES) * 2 * table.model.nunique()
    sizes = table.groupby(columns[:4]).size()
    if not (sizes == expected).all() or (args.out and len(sizes) != len(FIRST) * N * len(FITS) * len(ARMS)):
        raise ValueError('Incomplete exchange replays.')
    print(len(table), 'profiles checked, largest margin error', table.max_residual.max(), flush=True)
    if args.out:
        evaluate(table, args.out, tests=tests, params=[], scores=['count_gain'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    study = commands.add_parser('empirical')
    study.add_argument('root', type=Path)
    study.add_argument('out', type=Path)
    study.add_argument('--panels', choices=PANELS, nargs='+', default=PANELS)
    trial_options(commands.add_parser('simulated'))
    args = parser.parse_args()
    if args.mode == 'empirical':
        real(args)
    else:
        evaluate_replays(args)
