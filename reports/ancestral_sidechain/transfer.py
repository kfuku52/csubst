"""Compute held-out curves for transferring a local agreement effect across genes."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from csubst import empirical_urn as urn
from geometry import MAPS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from holdouts import KEY, projections
from calibration import calibrate, features, parent_distance
from prepare import matches, urn_profiles
from prior import coincidence_factor
from scores import score

GRID = (0., .125, .25, .5, 1., 2., 4.)
TERMS = ('matched_side', *MAPS)
BASES = ('N_moment', 'codon')


def local_features(parent, pairs, global_tv, maps):
    tv, valid = parent_distance(parent, pairs)
    common = global_tv >= 0
    mean = {}
    for key in MAPS:
        graph = csr_matrix(maps[key], dtype=float)
        count = (graph @ valid.T).T
        common &= count > 0
        mean[key] = np.divide((graph @ tv.T).T, count, out=np.zeros_like(tv), where=count > 0)
    effect = {'matched_side': mean['matched'] - mean['side']}
    for name in MAPS:
        effect[name] = global_tv - mean[name]
    for z in effect.values():
        z[~common] = 0.
        if not np.isfinite(z).all() or (np.abs(z) > 1. + 1.e-12).any():
            raise ValueError('Invalid TV contrast.')
    return effect, common


def background(root, previous):
    """Reconstruct held-out site-level global predictions, checking both sums and fitted slopes."""
    cb, y, codon, g, data, n, folds = projections(root)
    reference = pd.read_table(previous / 'heldout.tsv.gz')
    slopes = pd.read_table(previous / 'coefficients.tsv')
    slopes = slopes[slopes.model == 'global'].set_index(['base', 'fold_a', 'fold_b'])
    np.testing.assert_array_equal(cb[KEY], reference[KEY])
    np.testing.assert_allclose(y.sum(axis=1), reference.OCNany2spe, rtol=1.e-9, atol=1.e-12)
    pairs = cb[KEY].to_numpy()
    parent = data.aa_parent[data.aa_rows]
    edges = pd.read_table(root / 'contacts.tsv')
    global_tv = features(parent, pairs, edges)['global']
    group = cb[['fold_a', 'fold_b']].to_numpy()
    ids = g['_asrv_training_ids']
    result = {base: np.full_like(y, np.nan) for base in BASES}
    for job in np.unique(group, axis=0):
        train = ids[(folds[ids] >= 0) & ~np.isin(folds[ids], job)]
        use = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        if not np.isin(pairs[use], train).all() or np.isin(pairs[test], train).any():
            raise ValueError('Training branches overlap with the held-out folds.')
        rate, weight = urn.fit_site_rates(n[train], data.eligible[train])
        factor = coincidence_factor(rate, weight, n[train].sum())
        selected = use | test
        mass = matches(urn_profiles(g, data, train, rate), pairs[selected])
        for base, training, scoring in [('N_moment', mass[use[selected]], mass[test[selected]] * factor),
                                        ('codon', codon[use], codon[test])]:
            fitted = calibrate(y[use], training, [global_tv[use]])
            key = ('N' if base == 'N_moment' else base, *job)
            old = slopes.loc[key]
            np.testing.assert_allclose([weight, fitted.beta[0]], [old.weight, old.beta1], rtol=1.e-9, atol=1.e-12)
            result[base][test] = scoring * fitted.factors([global_tv[test]])
    for base, values in result.items():
        np.testing.assert_allclose(values.sum(axis=1), reference[base + ':global'], rtol=1.e-9, atol=1.e-12)
    return cb, y, result, parent, global_tv


def adjusted(base, y, z, gamma):
    """Compute row sums and allocation gain. A single multiplier conserves the gene total."""
    original = base.sum(axis=1)
    impossible = ((base == 0) & (y > 0)).any(axis=1)
    if gamma == 0. or not np.any(z):
        return original, np.where(impossible, np.nan, 0.)
    candidate = np.einsum('ij,ij->i', base, np.exp(gamma * z))
    scale = original.sum() / candidate.sum() if candidate.sum() else 1.
    adjusted = candidate * scale
    ratio = np.divide(candidate, original, out=np.ones_like(candidate), where=original > 0)
    gain = gamma * np.einsum('ij,ij->i', y, z) - y.sum(axis=1) * np.log(ratio)
    gain[impossible] = np.nan
    np.testing.assert_allclose(adjusted.sum(), original.sum(), rtol=1.e-12, atol=1.e-13)
    return adjusted, gain


def curves(cb, y, predictions, effect):
    bands = {}
    splits = {'all': np.ones(len(cb), dtype=bool), 'terminal': cb.terminal.to_numpy()}
    for name, use in splits.items():
        d = cb.dist_bl.to_numpy()[use]
        bands[name] = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    for base, original in predictions.items():
        frame = cb[['OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS']].copy()
        frame[base] = original.sum(axis=1)
        for term, z in effect.items():
            for gamma in GRID:
                key = base + ':local'
                frame[key], frame[key + ':allocation'] = adjusted(original, y, z, gamma)
                for subset, take in splits.items():
                    values = score(frame[take], bands[subset], base, 'local')
                    values.pop('model')
                    yield dict(subset=subset, term=term, gamma=gamma, **values)


def fingerprint(root, geometry, previous):
    digest = hashlib.sha256()
    for file in (Path(__file__), geometry, root / 'counts.tsv', root / 'contacts.tsv',
                 previous / 'heldout.tsv.gz', previous / 'coefficients.tsv'):
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def calculate(root, geometry, previous, out):
    source = fingerprint(root, geometry, previous)
    if out.is_file():
        saved = pd.read_table(out)
        if set(saved.source) != {source} or len(saved) != 2 * len(GRID) * len(TERMS) * len(BASES):
            raise ValueError('Use a new directory after a change in inputs or code.')
        return
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        with chdir(work), (work / 'projection.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            cb, y, predictions, parent, global_tv = background(root, previous)
        with np.load(geometry, allow_pickle=False) as graphs:
            effect, mask = local_features(parent, cb[KEY].to_numpy(), global_tv, graphs)
        table = pd.DataFrame(curves(cb, y, predictions, effect))
        table.insert(0, 'dataset', root.name)
        table['support'] = mask.mean()
        table['supported_matches'] = y[mask].sum() / y.sum() if y.sum() > 0 else np.nan
        table['source'] = source
        table.to_csv(work / 'curves.tsv', sep='\t', index=False, na_rep='NA', float_format='%.17g')
        (work / 'curves.tsv').replace(out)
    print(root.name, len(cb), 'held-out pairs verified.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fits', 'geometry', 'previous', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--available', action='store_true')
    args = parser.parse_args()
    genes = pd.read_table(args.geometry / 'geometry.tsv').gene
    args.out.mkdir(exist_ok=True)
    for gene in genes:
        root = args.fits.resolve() / gene
        previous = args.previous.resolve() / (gene + '-pred' if args.controls else gene)
        if args.available and not (previous / 'coefficients.tsv').is_file():
            continue
        calculate(root, args.geometry.resolve() / (gene + '.npz'), previous, args.out.resolve() / (gene + '.tsv'))


if __name__ == '__main__':
    main()
