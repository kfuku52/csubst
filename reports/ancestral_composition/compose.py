"""Pool pair-site exposures by site within background folds, keeping unsupported mass separate."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_replication'))
from conditional import contrasts, coordinates, geometry
from calibration import calibrate, features, parent_distance
from holdouts import KEY, matches, projections
from precision import BASES, raw

HERE = Path(__file__).resolve().parent
COLUMNS = ['V', 'A', 'P', 'S', 'Z', 'Zs']
MODELS = ('V', 'P', 'VA', 'VP', 'VS', 'VAP', 'VAS', 'VAPZ', 'VAPZs')


@dataclass
class Fold:
    ids: np.ndarray
    x: np.ndarray
    active: np.ndarray

    def collapse(self, values):
        cells = values[self.ids]
        sums = np.where(self.active, cells, 0.).sum(axis=0)
        return np.append(sums, cells[~self.active].sum())


def percentile(values, mask):
    result = np.zeros(len(values))
    n = mask.sum()
    if n:
        result[mask] = (rankdata(values[mask], method='average') - .5) / n - .5
    return result


def site_features(tv, valid, train, means, support, packing, shuffle):
    count = valid[train].sum(axis=0)
    total = np.where(valid[train], tv[train], 0.).sum(axis=0)
    v = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    flanks = np.array([1., 1., 0., 1., 1.])
    denom = np.convolve(np.pad((count > 0).astype(float), 2), flanks, 'valid')
    a = np.convolve(np.pad(v, 2), flanks, 'valid')
    a = np.divide(a, denom, out=np.zeros_like(v), where=denom > 0)
    centered = [percentile(v, support), percentile(a, support & (denom > 0)),
                percentile(packing, support), percentile(shuffle, support)]
    return np.column_stack([*centered, *(4. * means)])


def data(root, registry, *, on_fold=None):
    # The first projection gives the original clade selection and CLI
    # counts. Reconstruct all N/S components before decimal formatting.
    with TemporaryDirectory() as tmp, chdir(tmp):
        previous = projections(root)[0]
    cb, y, codon, empirical, info, audit = raw(root, previous)
    use = ~cb.sister.to_numpy()
    pairs = cb[KEY].to_numpy()[use]
    cb, y = cb[use].reset_index(drop=True), y[use]
    primary = dict(codon=matches(codon, pairs), empirical_all=matches(empirical, pairs))
    for col, target in [('codon', 'codon'), ('empirical_all', 'ECNany2spe')]:
        np.testing.assert_allclose(primary[col].sum(axis=1), cb[target], rtol=1.e-9, atol=1.e-12)
    parent = info.aa_parent[info.aa_rows]
    divergence = features(parent, pairs, pd.read_table(root / 'contacts.tsv'))['global']
    tv, valid = parent_distance(parent, pairs)
    xyz = coordinates(root, registry, y.shape[1])
    field = contrasts(tv, valid, xyz)
    packing = -geometry(xyz)[0]
    mapped = np.isfinite(xyz).all(axis=1)
    shuffle = packing.copy()
    shuffle[mapped] = np.random.default_rng(5083).permutation(packing[mapped])
    sets = cb[['fold_a', 'fold_b']].to_numpy()
    fitted = {base: np.full_like(y, np.nan) for base in BASES}
    folds = []
    for job in np.unique(sets, axis=0):
        train = ~np.isin(sets, job).any(axis=1)
        test = (sets == job).all(axis=1)
        if not train.any() or np.isin(pairs[train], pairs[test]).any():
            raise ValueError('Invalid background partition.')
        means, count = field.training(train)
        x = site_features(tv, valid, train, means, count > 0, packing, shuffle)
        fold = Fold(np.flatnonzero(test), x, field.support[test] & (count > 0))
        folds.append(fold)
        if on_fold is not None:
            mask = field.support[train] & (count > 0)
        for base, e in primary.items():
            fit = calibrate(y[train], e[train], [divergence[train]])
            fitted[base][test] = e[test] * fit.factors([divergence[test]])
            if on_fold is not None:
                background = e[train] * fit.factors([divergence[train]])
                on_fold(base, job, fold, y[train], background, mask, fitted[base][test], y[test])
    np.testing.assert_array_equal(np.sort(np.concatenate([f.ids for f in folds])), np.arange(len(y)))
    if audit['raw_conflicts'] or not all(np.isfinite(e).all() for e in fitted.values()):
        raise ValueError(f'Incomplete predictions for {root.name}')
    return cb, y, fitted, folds


def compress(y, base, folds):
    result = {name: np.stack([f.collapse(v) for f in folds]) for name, v in dict(y=y, **base).items()}
    for name, values in dict(y=y, **base).items():
        np.testing.assert_allclose(result[name].sum(), values.sum(), rtol=1.e-12)
        if ((values < 0.) | ~np.isfinite(values)).any():
            raise ValueError('Invalid counts.')
        if ((values == 0.) & (y > 0.)).any():
            raise ValueError('Unreachable positive count in a fitted profile.')
    x = np.stack([np.vstack([f.x, np.zeros(len(COLUMNS))]) for f in folds])
    return dict(x=x, **result)


def registry(panel):
    source = HERE.parent / ('ancestral_' + panel) / 'manifest.tsv'
    chosen = pd.read_table(source).set_index('gene')
    coords = (pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv').set_index('gene')
              if panel == 'taxa' else chosen)
    return sorted(chosen.index[chosen.status == 'included']), coords


def prepare(fits, out):
    genes, coords = registry('enzymes')
    out.mkdir()
    for gene in genes:
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            cb, y, fitted, folds = data(fits / gene, coords)
            stats = compress(y, fitted, folds)
        np.savez_compressed(out / (gene + '.npz'), gene=gene, columns=COLUMNS, **stats)
        print(gene, len(cb), 'pairs,', len(folds), 'prediction folds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    prepare(args.fits.resolve(), args.out.resolve())
