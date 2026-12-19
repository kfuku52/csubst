"""Compare different patterns of site-specific decay on the same held-out branch pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apply_varying import ADDITIONAL, MAIN, RULES, VARIABLE, check_profiles, version
from fit_varying import BASES, COMP, HERE, NAMES, PANELS, sample
from support import verify as check_bands
from evaluate_all_sites import QUARTILES, TESTS as STATIC, contrast, dispersion
from evaluate_positions import evaluate
from position_controls import DIAGNOSTICS, CONTROLS, verify
from varying import RADIUS

PRIMARY = [('global', 'none')]
for prefix, models in RULES.items():
    for reference in ['VA', 'VAS', 'global']:
        control = 'global' if reference == 'global' else prefix + '_' + reference
        PRIMARY.append((prefix + '_VAP', control))
    PRIMARY.append((prefix + '_VA', 'global'))
    if 'P' in models:
        PRIMARY.extend([(prefix + '_P', prefix + '_S'), (prefix + '_P', 'global')])
REPEAT = [('contact', 'none'), ('matched', 'none'), ('combined', 'matched'),
          ('capped', 'matched'), ('twice', 'matched'), ('combined', 'twice')]
REPEAT.extend(k for k in STATIC if k not in PRIMARY)
INDEX = ['dataset', 'baseline', 'model']


def verify_profiles(table, parameters, bands, panel, genes):
    validation = panel in ['validation', 'validation_outside']
    expected = MAIN + (ADDITIONAL if validation else [])
    wanted = pd.MultiIndex.from_product([genes, BASES, expected])
    if (table.duplicated(INDEX).any() or set(table.set_index(INDEX).index) != set(wanted)
            or any(set(t.panel) != {panel} for t in (table, bands, parameters))):
        raise ValueError('Missing, duplicate or misidentified gene predictions.')
    for _, group in table.groupby(INDEX[:2]):
        for k in ['observed_n', 'observed_s', 'expected_s', 'pairs']:
            np.testing.assert_allclose(group[k], group[k].iloc[0], rtol=1.e-12, atol=1.e-14)
    q = table[QUARTILES].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    np.testing.assert_allclose(table.abs_log_ratio, np.abs(logs[:, 0] - logs[:, -1]), atol=1.e-12)
    np.testing.assert_allclose(table.profile_rms, dispersion(logs)[:, 0], atol=1.e-12)
    np.testing.assert_allclose(table.joint_gain, table.allocation_gain + table.count_gain, atol=1.e-12)
    for base in BASES:
        check_bands(bands[bands.baseline == base], table[table.baseline == base], genes)
    expected = table[table.model.isin(VARIABLE)].set_index(INDEX).pairs.sort_index()
    keys = ['dataset', 'baseline', 'fold_a', 'fold_b']
    if (parameters.duplicated([*keys, 'model']).any()
            or set(parameters.groupby(keys).size()) != {len(VARIABLE)}
            or (parameters.groupby(keys)[['training', 'testing', 'slope']].nunique() != 1).any().any()):
        raise ValueError('Inconsistent calibration folds.')
    pd.testing.assert_series_equal(parameters.groupby(INDEX).testing.sum().sort_index(), expected, check_names=False)
    x = parameters[list(NAMES)].to_numpy()
    s, sd = parameters.slope.to_numpy(), parameters.sd.to_numpy()
    smooth = parameters.model.str.startswith('smooth_')
    if (not np.isfinite(parameters[[*NAMES, 'slope', 'sd']]).all().all() or (sd < 0.).any()
            or (s < 0.).any() or (s > np.log(100.) + 1.e-11).any() or (sd > s + 1.e-11).any()
            or (np.abs(x).sum(axis=1) > 1. + 1.e-11).any()
            or (np.linalg.norm(x[smooth], axis=1) > RADIUS + 1.e-11).any()):
        raise ValueError('Invalid slope distribution.')
    if not validation:
        old = pd.read_table(COMP / 'shrink_genes.tsv')
        check_profiles(table, old[old.panel == panel])
        previous = pd.read_table(HERE / 'bands.tsv')
        fields = ['dataset', 'baseline', 'quartile']
        pd.testing.assert_frame_equal(bands.set_index(fields).sort_index(),
                                      previous[previous.panel == panel].set_index(fields).sort_index(),
                                      check_exact=False, rtol=1.e-9, atol=1.e-12)


def load(root, panel):
    genes, _ = sample(panel)
    folder = root / ('varied-' + panel)
    current = version()
    if (folder / 'run.txt').read_text() != current + '\n' + panel + '\nFalse\n':
        raise ValueError('Unexpected source or settings.')

    def read(suffix):
        return pd.concat([pd.read_table(folder / (gene + suffix)) for gene in genes], ignore_index=True)

    table, params, bands = map(read, ['.tsv', '.parameters.tsv', '.bands.tsv'])
    verify_profiles(table, params, bands, panel, genes)
    summary = params.assign(zero=params.slope == 0., cap=params.slope >= np.log(100.) - 1.e-12)
    strengths = summary.groupby(['panel', *INDEX], as_index=False)[['slope', 'sd', 'zero', 'cap', *NAMES]].mean()
    quality = pd.read_table(HERE / 'validation/quality.tsv' if panel == 'validation' else
                            HERE.parent / ('ancestral_replication/nonmammals' if panel == 'outside'
                                           else 'ancestral_' + panel) / 'quality.tsv')
    if sorted(quality.gene) != genes:
        raise ValueError('Wrong genes in quality table.')
    tests = PRIMARY + (REPEAT if panel == 'validation' else [])
    effects = pd.DataFrame(contrast(table, genes, tests)).assign(panel=panel)
    output = dict(genes=table, strengths=strengths, contrasts=effects)
    keep = sorted(quality.loc[(quality.nonfinite == 0) & (quality.warning_lines == 0), 'gene'])
    if keep and len(keep) != len(genes):
        rows = table[table.dataset.isin(keep)]
        output['sensitivity'] = pd.DataFrame(contrast(rows, keep, tests)).assign(panel=panel)
    if panel == 'validation':
        output['bands'] = bands
        locations, displacement = [], []
        for gene in genes:
            with np.load(folder / (gene + '.npz'), allow_pickle=False) as record:
                if (str(record['version']) != current or str(record['panel']) != panel
                        or str(record['gene']) != gene):
                    raise ValueError('Invalid layout controls.')
                verify(record, table[table.dataset == gene])
                locations.append(record['values'])
                for label, row in zip(CONTROLS, record['audit'].mean(axis=1), strict=True):
                    displacement.append(dict(panel=panel, dataset=gene, control=label, mapped=int(record['mapped']),
                                             **dict(zip(DIAGNOSTICS, row, strict=True))))
        values = np.stack(locations)
        stats, summary = evaluate(panel, genes, values)
        output.update(positions=pd.DataFrame(stats), position_effects=pd.DataFrame(summary),
                      displacements=pd.DataFrame(displacement))
        if keep and len(keep) != len(genes):
            _, reduced = evaluate(panel, keep, values[np.isin(genes, keep)])
            output['position_sensitivity'] = pd.DataFrame(reduced)
    return output


def summarize(args):
    all_tables = {}
    for panel in args.panels:
        for key, table in load(args.root, panel).items():
            all_tables.setdefault(key, []).append(table)
    args.out.mkdir()
    for key, group in all_tables.items():
        frame = pd.concat(group)
        frame = frame[['panel', *frame.columns.drop('panel')]]
        frame.to_csv(args.out / ('varying_' + key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(key, len(frame), 'rows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'out']:
        cli.add_argument(name, type=Path)
    cli.add_argument('--panels', nargs='+', choices=PANELS, default=PANELS)
    summarize(cli.parse_args())
