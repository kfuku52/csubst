"""Apply the prespecified contact, class and packing predictions in a single clade traversal."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from apply_varying import allocation_gain, calibrate, contact_controls, inputs, moved, partitions, weights_for
from bands import totals
from class_inputs import read, version
from conditional_sites import allocate
from distance_inputs import BASES, KEY, MODELS as PREVIOUS, load, reference, signature
from evaluate_classes import COLUMNS, profiles
from fit_varying import HERE, NAMES, sample
from margin_inputs import TERMS
from parent_classes import MODELS as CLASSES, predict, predictors

PANEL = 'confirmation'
REGISTRY = HERE / PANEL
MODELS = list(dict.fromkeys([*PREVIOUS, *CLASSES]))


def collect(root, panel, coordinates):
    cb, y, primary, parent, tv, valid, wide, mapping = inputs(root, coordinates)
    pairs = cb[KEY].to_numpy()
    maps = predictors(parent, pairs, pd.read_table(root / 'contacts.tsv'))
    weights = weights_for(root.name, panel)
    assignments = np.full(len(cb), -1, dtype=int)
    estimates = {label: {key: np.full((2, len(cb)), np.nan) for key in MODELS} for label in BASES}
    locations = {label: {key: np.full(len(cb), np.nan) for key in TERMS} for label in BASES}
    for i, (_, train, fold) in enumerate(partitions(cb, tv, valid, mapping)):
        ids = fold.ids
        if (assignments[ids] != -1).any():
            raise ValueError('Repeated clade prediction.')
        assignments[ids] = i
        test = np.zeros(len(y), dtype=bool)
        test[ids] = True
        for label, b in primary.items():
            block = estimates[label]
            obs, original = y[ids], b[ids]
            block['raw'][:, ids] = np.stack([original.sum(axis=1), np.zeros(len(ids))])
            for key, profile, _, _ in predict(y, b, maps, train, test):
                block[key][:, ids] = np.stack([profile.sum(axis=1), allocation_gain(obs, original, profile)])
            for key, profile in contact_controls(y, b, maps, train, ids):
                name = 'global' if key == 'matched' else key
                raw = np.stack([profile.sum(axis=1), allocation_gain(obs, original, profile)])
                if name in ['global', 'contact']:
                    np.testing.assert_allclose(block[name][:, ids], raw, atol=1.e-13, rtol=1.e-11, equal_nan=True)
                block[name][:, ids] = raw
            fit = calibrate(y[train], b[train], [wide[train]])
            all_sites = original * fit.factors([wide[ids]])
            block['all_global'][:, ids] = np.stack([all_sites.sum(axis=1), allocation_gain(obs, original, all_sites)])
            for key, value, profile in moved(all_sites, fold, weights[label]):
                location = allocation_gain(obs, original, profile if profile is not None else all_sites)
                block[key][:, ids] = np.stack([value, location])
            for key in TERMS:
                z = fold.x[:, :len(NAMES)] @ weights[label]['site_' + key]
                _, contribution = allocate(original, obs, fold.active, z)
                locations[label][key][ids] = contribution.sum(axis=1)
    np.testing.assert_array_equal(np.unique(assignments), np.arange(15))
    for label in BASES:
        raw = estimates[label]['raw'][0]
        for values in estimates[label].values():
            if not np.isfinite(values[0]).all() or (values[0] < 0.).any() or np.isinf(values[1]).any():
                raise ValueError('Invalid predicted total or location score.')
            np.testing.assert_array_equal(values[0] > 0., raw > 0.)
    return cb, assignments, estimates, locations


def summarize(cb, estimates, locations, panel, gene):
    original = {k: cb[k].to_numpy() for k in COLUMNS}
    metrics, site = [], []
    band = np.searchsorted(cb.dist_bl.quantile([.25, .5, .75]).to_numpy(), cb.dist_bl)
    obs = original['OCNany2spe']
    for label in BASES:
        block = estimates[label]
        for row in profiles(original, label, block['raw'][0], block):
            metrics.append(dict(panel=panel, dataset=gene, **row))
        for i, name in enumerate(['all', 'q1', 'q2', 'q3', 'q4']):
            use = np.ones(len(obs), dtype=bool) if i == 0 else band == i-1
            mass = obs[use].sum()
            scores = {k: v[use].sum() / mass if mass else np.nan for k, v in locations[label].items()}
            site.append(dict(panel=panel, dataset=gene, baseline=label, band=name, observed_n=mass, **scores))
    return pd.DataFrame(metrics), pd.DataFrame(totals(cb, panel, gene)), pd.DataFrame(site)


def check(root, panel, output, estimates, cb, assignments):
    """Recompute archived totals and location gains, including two independent frozen-weight calculations."""
    gene = root.name
    previous, bands = reference(panel)
    cache = output / ('distance-' + panel) / (gene + '.npz')
    earlier = load(cache, panel, gene, signature(), previous)
    grouped = read(output / 'classes' / panel / cache.name, earlier, panel, gene, version())
    np.testing.assert_array_equal(assignments, earlier['group'])
    np.testing.assert_array_equal(cb[KEY], earlier['pairs'])
    for label in BASES:
        for key in PREVIOUS:
            np.testing.assert_allclose(estimates[label][key][0], earlier[label + '/' + key], rtol=1.e-10, atol=1.e-13)
        for k, key in enumerate(CLASSES):
            old = np.stack([grouped[label][k], grouped[label + '/location'][k]])
            np.testing.assert_allclose(estimates[label][key], old, rtol=1.e-10, atol=1.e-13, equal_nan=True)
    return bands[bands.dataset == gene]


def compare(rows, bands, panel, gene):
    _, current, sites = rows
    old = pd.read_table(HERE / 'margin_sites.tsv')
    prior = old[(old.panel == panel) & (old.dataset == gene) & (old.band != 'near_minus_far')]
    for a, b, keys in [(current, bands, ['baseline', 'quartile']), (sites, prior, ['baseline', 'band'])]:
        x, y = [t.set_index(keys).sort_index() for t in (a, b)]
        pd.testing.assert_frame_equal(x[y.columns], y, check_exact=False, check_dtype=False, rtol=1.e-9, atol=1.e-12)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--check', nargs=2, metavar=('PANEL', 'GENE'))
    cli.add_argument('--previous', type=Path, help='Directory with distance-PANEL and classes subdirectories.')
    args = cli.parse_args()
    if bool(args.check) != bool(args.previous):
        cli.error('Pass both --check and --previous when replaying a previous gene.')
    if args.check:
        panel, gene = args.check
        if panel not in ['enzymes', 'replication', 'validation']:
            cli.error('Select one of the three earlier mammalian panels.')
        genes, coords = sample(panel)
        if gene not in genes:
            cli.error('Unknown reference gene.')
        genes = [gene]
    else:
        panel = PANEL
        coords = pd.read_table(REGISTRY / 'manifest.tsv').set_index('gene')
        genes = sorted(coords.index[coords.status == 'included'])
        if (args.fits / 'quality.tsv').read_bytes() != (REGISTRY / 'quality.tsv').read_bytes():
            raise ValueError('These fits do not match the frozen audit.')
    out = args.out.resolve()
    out.mkdir()
    records = []
    for gene in genes:
        root = args.fits.resolve() / gene
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            cb, assignments, estimates, locations = collect(root, panel, coords)
        rows = summarize(cb, estimates, locations, panel, gene)
        if args.check:
            old = check(root, panel, args.previous, estimates, cb, assignments)
            compare(rows, old, panel, gene)
        records.append(rows)
        print(panel, gene, len(cb), 'pairs and', len(rows[0]), 'profiles checked', flush=True)
    for name, tables in zip(['genes', 'bands', 'sites'], zip(*records, strict=True), strict=True):
        pd.concat(tables, ignore_index=True).to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA',
                                                    mode='x', float_format='%.17g')


if __name__ == '__main__':
    main()
