"""Assess attenuation on complete clade holdouts, with the unchanged weights as controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predict_shrinkage import BASES, HERE, METHODS, MODELS, SAMPLES, setup
from evaluate_all_sites import CHECK, OBJECTIVES, QUARTILES, contrast, dispersion, validate

KEY = ['dataset', 'baseline']
TESTS = [('damped_global', 'none'), ('damped_global', 'global')]
for kind in OBJECTIVES:
    name = kind + '_VAP'
    TESTS.extend([('damped_' + kind + '_VA', kind + '_VA'), ('damped_' + name, name)])
    TESTS.extend(('damped_' + name, 'damped_' + k) for k in ['global', kind + '_VA', kind + '_VAS'])
PARAMS = ['raw_slope', 'slope', 'r_global', 't', 'r_site', 'h']


def verify_background(fits, frame):
    cols = [*KEY, 'fold_a', 'fold_b']
    if (fits.duplicated(cols).any() or set(fits.panel) != set(frame.panel)
            or not np.isfinite(fits[[*PARAMS, 'mass']]).all().all()
            or (fits[['fold_a', 'mass', *PARAMS]] < 0.).any().any()
            or (fits[['training', 'testing']] <= 0).any().any()
            or (fits[['r_global', 't', 'r_site', 'h']] > 1.).any().any()
            or (fits.fold_b < fits.fold_a).any()):
        raise ValueError('Invalid calibration records.')
    np.testing.assert_allclose(fits.slope, fits.raw_slope * fits.r_global, atol=1.e-13)
    np.testing.assert_allclose(fits.h, fits.t * fits.r_site, atol=1.e-13)
    displayed = frame[frame.model == 'none'].set_index(KEY).pairs.sort_index()
    pd.testing.assert_series_equal(fits.groupby(KEY).testing.sum().sort_index(), displayed, check_names=False)
    groups = fits.groupby(['dataset', 'fold_a', 'fold_b'])
    if (groups.size() != len(BASES)).any() or (groups[['training', 'testing', 'mass']].nunique() != 1).any().any():
        raise ValueError('Background or test pairs differ between baselines.')
    fits = fits.assign(global_zero=fits.slope == 0., h_zero=fits.h == 0.)
    values = ['mass', *PARAMS, 'global_zero', 'h_zero']
    return fits.groupby(['panel', *KEY], as_index=False)[values].mean()


def load(root, panel, ref):
    genes, _ = setup(panel)
    folder = root / ('shrink-' + panel)
    frame, fits = (pd.concat([pd.read_table(folder / (gene + suffix)) for gene in genes], ignore_index=True)
                   for suffix in ['.tsv', '.params.tsv'])
    key = KEY + ['model']
    required = pd.MultiIndex.from_product([genes, BASES, ['none', *MODELS]])
    if (set(frame.panel) != {panel} or frame.duplicated(key).any() or set(frame.set_index(key).index) != set(required)):
        raise ValueError('Incomplete set of fitted models.')
    unchanged = ['none', 'global', *METHODS]
    a, b = [data[data.model.isin(unchanged)].set_index(key)[CHECK].sort_index() for data in (frame, ref)]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1.e-9, atol=1.e-12)
    for prefix in ['', 'damped_']:
        cluster = [prefix + k for k in ['global', *METHODS]]
        validate(frame[frame.model.isin(cluster)], panel, genes, methods=cluster)
    for _, block in frame.groupby(KEY):
        for column in ['pairs', 'observed_n', 'observed_s', 'expected_s']:
            np.testing.assert_allclose(block[column], block[column].iloc[0], rtol=1.e-12)
    params = verify_background(fits, frame)
    q = frame[QUARTILES].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    return genes, frame.assign(profile_rms=dispersion(logs)[:, 0]), params


def run(args):
    reference = pd.read_table(args.reference / 'all_genes.tsv')
    tables = {'genes': [], 'strengths': [], 'contrasts': [], 'sensitivity': []}
    for panel in args.panels:
        if panel == 'outside':
            data = pd.read_table(args.outside / 'genes.tsv')
            directory = HERE.parent / 'ancestral_replication/nonmammals'
        else:
            data = reference[reference.panel == panel]
            directory = HERE.parent / ('ancestral_' + panel)
        genes, frame, params = load(args.root, panel, data)
        tables['genes'].append(frame)
        tables['strengths'].append(params)
        tables['contrasts'].append(pd.DataFrame(contrast(frame, genes, TESTS)).assign(panel=panel))
        audit = pd.read_table(directory / 'quality.tsv')
        if sorted(audit.gene) != genes:
            raise ValueError('Expected quality diagnostics for every gene.')
        keep = sorted(audit.loc[audit[['warning_lines', 'nonfinite']].eq(0).all(axis=1), 'gene'])
        if keep and len(keep) < len(genes):
            sample = frame[frame.dataset.isin(keep)]
            tables['sensitivity'].append(pd.DataFrame(contrast(sample, keep, TESTS)).assign(panel=panel))
    args.out.mkdir()
    for key, blocks in tables.items():
        if not blocks:
            continue
        frame = pd.concat(blocks)
        frame = frame[['panel', *frame.columns.drop('panel')]]
        frame.to_csv(args.out / ('shrink_' + key + '.tsv'), sep='\t', index=False, float_format='%.10g', na_rep='NA')
        print(key, len(frame), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['root', 'reference', 'outside', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--panels', nargs='+', choices=SAMPLES, default=SAMPLES)
    run(parser.parse_args())
