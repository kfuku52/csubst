"""Transfer the frozen comparisons to disjoint taxa and compare the same genes on both sides."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from apply_varying import predict
from evaluate_varying import verify_profiles
from evaluate_margins import (BASES, HERE, INDEX, LOSSES, METRICS, NUMBERS, analyze, bounds, frequencies,
                              weighted_mean)
from evaluate_positions import evaluate
from fit_varying import inputs, sample
from margin_inputs import collect
from position_controls import CONTROLS, DIAGNOSTICS

PANEL = 'validation_outside'
SOURCE = 'validation'
REGISTRY = HERE / 'validation/nonmammals'
TESTS = [('contact', 'none'), ('matched', 'none'), ('combined', 'matched'), ('capped', 'matched'),
         ('twice', 'matched'), ('combined', 'twice'), ('global', 'none'), ('pair_VA', 'global'),
         ('pair_VAP', 'pair_VA'), ('pair_VAP', 'pair_VAS'), ('common_VAP', 'common_VA'),
         ('smooth_VAP', 'smooth_VA'), ('balanced_contact', 'none'), ('balanced_global', 'none')]


def apply(fits, out, genes, coords, panel=PANEL):
    profiles, parameters, bands, audit, diagnostics = [], [], [], [], []
    margins, locations, checks = [], [], []
    for gene in genes:
        root = fits / gene
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / f'{panel}-{gene}.log').open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            results, params, raw, layouts = predict(*inputs(root, coords), root, panel, repeat=True)
            rows, sites, tests = analyze(collect(root, panel, coords), panel, gene)
        for control, values in zip(CONTROLS, layouts['audit'].mean(axis=1), strict=True):
            diagnostics.append(dict(panel=panel, dataset=gene, control=control, mapped=int(layouts['mapped']),
                                    **dict(zip(DIAGNOSTICS, values, strict=True))))
        profiles.append(results)
        parameters.append(params)
        bands.append(raw)
        audit.append(layouts['values'])
        margins.extend(rows)
        locations.extend(sites)
        checks.extend(tests)
        print(panel, gene, results.pairs.iloc[0], 'pairs', flush=True)
    table, params, counts = [pd.concat(items, ignore_index=True) for items in (profiles, parameters, bands)]
    verify_profiles(table, params, counts, panel, genes)
    positions, _ = evaluate(panel, genes, np.stack(audit))
    return dict(varying_genes=table, varying_bands=counts, varying_positions=pd.DataFrame(positions),
                varying_displacements=pd.DataFrame(diagnostics), margin_genes=pd.DataFrame(margins),
                margin_sites=pd.DataFrame(locations), margin_audit=pd.DataFrame(checks))


def comparison(data, genes, base):
    """Pair each estimate with the same observations, and with an independent calculation of location gains."""
    def extract(key):
        frame = data[key]
        return frame[frame.baseline == base].set_index('dataset').sort_index()

    table, margins, sites, controls = map(extract, ['varying_genes', 'margin_genes', 'margin_sites', 'varying_positions'])
    for new, old in [('none', 'raw'), ('contact', 'contact'), ('matched', 'global')]:
        left = table[table.model == new].loc[genes, NUMBERS]
        right = margins[margins.model == old].loc[genes, NUMBERS]
        np.testing.assert_allclose(left, right, equal_nan=True, rtol=1.e-8, atol=1.e-11)
    add = margins[margins.model.isin(['raw_contact', 'raw_global'])].copy()
    add['model'] = add.model.str.replace('raw_', 'balanced_', regex=False)
    frame = pd.concat([table, add])
    q = frame[['q1', 'q4']].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    frame['signed'] = logs[:, 0] - logs[:, 1]
    np.testing.assert_allclose(frame.signed.abs(), frame.abs_log_ratio, rtol=1.e-9, atol=1.e-9)
    values = {key: block.loc[genes] for key, block in frame.groupby('model')}
    for model, control in TESTS:
        for metric in [*METRICS, 'signed']:
            yield (model, control, metric), np.stack([values[k][metric] for k in [control, model]])
    layout = controls[controls.metric == 'site_after_raw'].loc[genes].copy()
    row = sites[sites.band == 'all'].loc[genes]
    np.testing.assert_allclose(layout[['VA', 'VAP']], row[['VA', 'VAP']], rtol=1.e-9, atol=1.e-12)
    layout['VAS'] = row.VAS
    for name in ['VA', 'VAS', *CONTROLS]:
        yield ('VAP', name, 'site_after_raw'), layout[[name, 'VAP']].to_numpy().T


def summarize(values, sign, weights):
    delta = sign * (values[1] - values[0])
    good = np.isfinite(delta)
    draws = weighted_mean(weights, delta) if weights is not None else [np.nan]
    low, high = bounds(draws) if good.sum() >= 2 else (np.nan, np.nan)
    before, after = values[:, good].mean(axis=1) if good.any() else (np.nan, np.nan)
    return dict(eligible=len(delta), valid=good.sum(), wins=(delta > 0.).sum(),
                before=before, after=after, gain=draws[0], low=low, high=high)


def effects(genes, mammal, outside, flags):
    for base in BASES:
        matrices, floor = [], []
        for data in (mammal, outside):
            matrices.append(dict(comparison(data, genes, base)))
            counts = data['varying_bands']
            selected = counts[counts.baseline == base]
            columns = ['observed_n', 'observed_s', 'expected_n', 'expected_s']
            floor.append(selected.groupby('dataset')[columns].min().min(axis=1).loc[genes].to_numpy())
        group = np.stack(floor)
        subsets = {'all': np.ones_like(group, dtype=bool), 'floor1': group >= 1., 'floor5': group >= 5.}
        if flags.any():
            subsets['clean'] = ~flags
        for subset, masks in subsets.items():
            # The paired difference always uses the intersection of eligible genes.
            for j, mask in enumerate([*masks, masks.all(axis=0)]):
                size = mask.sum()
                weights = frequencies(size, np.random.default_rng(91183), 10000) if size else None
                for key, m in matrices[0].items():
                    model, control, metric = key
                    n = matrices[1][key]
                    if n.shape != m.shape or m.shape != (2, len(genes)):
                        raise ValueError('Missing or duplicated gene predictions.')
                    sign = -1. if metric in LOSSES else 1.
                    if j == 2:
                        values = sign * np.stack([m[1] - m[0], n[1] - n[0]])
                        sign = 1.
                    else:
                        values = [m, n][j]
                    yield dict(panel=[SOURCE, PANEL, 'difference'][j], baseline=base, subset=subset,
                               model=model, control=control, metric=metric,
                               **summarize(values[:, mask], sign, weights))


def previous(names, genes):
    result = {}
    for name in names:
        frame = pd.read_table(HERE / (name + '.tsv'))
        result[name] = frame[(frame.panel == SOURCE) & frame.dataset.isin(genes)]
    return result


def replay(archive, current):
    for key, table in current.items():
        columns = [k for k in [*INDEX, 'model', 'quartile', 'control', 'band', 'metric'] if k in table]
        a, b = [data.set_index(columns).sort_index() for data in (archive[key], table)]
        if not a.index.is_unique:
            raise ValueError('Non-unique mammalian reference.')
        pd.testing.assert_frame_equal(a, b[a.columns], check_exact=False, rtol=1.e-9, atol=1.e-12)
    print('All matched mammalian predictions reproduced.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--replay', type=Path, help='Also recompute the matched mammalian references.')
    args = cli.parse_args()
    manifest = pd.read_table(REGISTRY / 'manifest.tsv')
    genes = sorted(manifest.loc[manifest.status == 'included', 'gene'])
    _, coords = sample(SOURCE)
    flags = []
    for folder in [REGISTRY.parent, REGISTRY]:
        quality = pd.read_table(folder / 'quality.tsv').set_index('gene').loc[genes]
        flags.append(((quality.nonfinite > 0) | (quality.warning_lines > 0)).to_numpy())
    if (REGISTRY / 'quality.tsv').read_bytes() != (args.fits / 'quality.tsv').read_bytes():
        raise ValueError('Nonmammalian fits do not match the reconstruction audit.')
    out = args.out.resolve()
    out.mkdir()
    data = apply(args.fits.resolve(), out, genes, coords)
    mammal = previous(data, genes)
    if args.replay:
        replay(mammal, apply(args.replay.resolve(), out, genes, coords, SOURCE))
    data['effects'] = pd.DataFrame(effects(genes, mammal, data, np.stack(flags)))
    for name, table in data.items():
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.17g')
        print(name, len(table), 'rows')


if __name__ == '__main__':
    main()
