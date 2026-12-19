"""Apply the same background shrinkage to all six all-site predictors in every test fold."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from all_sites import BASES, KEY, counts, divergence, parent_distance, registry, structural, unmasked_fold
from compose import HERE
from conditional import PANELS, coordinates
from coupling import allocation_gain
from fit_all_sites import load_weights
from predict_all_sites import METHODS, moved
from scores import score
from shrinkage import BackgroundFit

MODELS = ['global', *METHODS, 'damped_global', *['damped_' + k for k in METHODS]]
SAMPLES = [*PANELS, 'outside']


def setup(panel):
    genes, coords = registry('replication' if panel == 'outside' else panel)
    if panel == 'outside':
        extra = pd.read_table(HERE.parent / 'ancestral_replication/nonmammals/manifest.tsv')
        genes = sorted(extra.loc[extra.status == 'included', 'gene'])
    return genes, coords


def weights_for(gene, panel):
    omit = gene if panel in ['enzymes', 'taxa'] else None
    return load_weights(HERE / 'all_weights.tsv', omit)


def predictions(b, y, g, valid, train, fold, weights):
    if train[fold.ids].any():
        raise ValueError('Overlapping test and training pairs.')
    fitted = BackgroundFit.fit(y[train], b[train], g[train], valid[train], fold.x, weights)
    initial = b[fold.ids]
    observed = y[fold.ids]
    values, allocations = {}, {}
    for prefix, slope, coefs in [('', fitted.raw, weights), ('damped_', fitted.damped, fitted.scale(weights))]:
        profile = initial * slope.factors([g[fold.ids]])
        prior = prefix + 'global'
        values[prior] = profile.sum(axis=1)
        allocations[prior] = allocation_gain(observed, initial, profile)
        for key, totals, matrix in moved(profile, fold, coefs):
            name = prefix + key
            values[name] = totals
            allocations[name] = (allocations[prior] if matrix is None else allocation_gain(observed, initial, matrix))
            if prefix and fitted.h == 0.:
                np.testing.assert_allclose(totals, values[prior], rtol=1.e-12, atol=1.e-14)
    return values, allocations, fitted.parameters()


def estimate(root, panel, coords):
    cb, y, primary, parent = counts(root)
    pairs = cb[KEY].to_numpy()
    jobs = cb[['fold_a', 'fold_b']].to_numpy()
    tv, valid = parent_distance(parent, pairs)
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    weights = weights_for(root.name, panel)
    params = []
    arrays = {}
    for label, b in primary.items():
        arrays[label] = b.sum(axis=1)
        for model in MODELS:
            for tail in ['', ':allocation']:
                arrays[label + ':' + model + tail] = np.full(len(y), np.nan)
    seen = np.zeros(len(cb), dtype=int)
    for job in np.unique(jobs, axis=0):
        train = ~np.isin(jobs, job).any(axis=1)
        test = (jobs == job).all(axis=1)
        if np.isin(pairs[train], pairs[test]).any() or not train.any():
            raise ValueError('Invalid calibration fold.')
        seen[test] += 1
        fold = unmasked_fold(tv, valid, train, test, mapping)
        for label, b in primary.items():
            values, gains, row = predictions(b, y, g, valid, train, fold, weights[label])
            params.append(dict(panel=panel, dataset=root.name, baseline=label, fold_a=job[0], fold_b=job[1],
                               training=train.sum(), testing=test.sum(), mass=y[train].sum(), **row))
            for key in MODELS:
                arrays[label + ':' + key][test] = values[key]
                arrays[label + ':' + key + ':allocation'][test] = gains[key]
    np.testing.assert_array_equal(seen, 1)
    frame = cb.assign(**arrays)
    band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
    rows = []
    for label in BASES:
        for method in ['none', *MODELS]:
            result = score(frame, band, label, method)
            rows.append(dict(dataset=root.name, panel=panel, **result,
                             joint_gain=result['count_gain'] + result['allocation_gain']))
    return pd.DataFrame(rows), pd.DataFrame(params)


def run(args):
    root, out = args.fits.resolve(), args.out.resolve()
    genes, coords = setup(args.panel)
    out.mkdir(exist_ok=args.resume)
    signature = out / 'settings.txt'
    files = [Path(__file__), HERE / 'shrinkage.py', HERE / 'all_weights.tsv']
    settings = args.panel + '\n' + '\n'.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in files) + '\n'
    if args.resume:
        if signature.read_text() != settings:
            raise ValueError('Changed panel, weights or shrinkage procedure.')
    else:
        signature.write_text(settings)
    for gene in genes:
        profile = out / (gene + '.tsv')
        strengths = out / (gene + '.params.tsv')
        if profile.exists() and strengths.exists():
            continue
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            tables = estimate(root / gene, args.panel, coords)
            for table, path in zip(tables, [profile, strengths], strict=True):
                target = Path(tmp) / path.name
                table.to_csv(target, sep='\t', index=False, float_format='%.17g', na_rep='NA')
                target.replace(path)
        print(gene, args.panel, len(tables[1]), 'calibrations', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=SAMPLES)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--resume', action='store_true')
    run(cli.parse_args())
