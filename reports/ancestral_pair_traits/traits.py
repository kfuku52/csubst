"""Reduce held-out site predictions to the expected site traits of each branch pair."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_composition'))
from compose import BASES, COLUMNS, HERE, data, registry
from predict_composition import selections
from conditional import PANELS

NAMES = COLUMNS[:4]
MODELS = ('V', 'P', 'VA', 'VAP', 'VAS')
LIMIT = np.log(100.)


def expected(b, active, x):
    """Average over all sites, giving unsupported cells zero trait value."""
    mass = b.sum(axis=1, keepdims=True)
    total = np.where(active, b, 0.) @ x
    return np.divide(total, mass, out=np.zeros_like(total), where=mass > 0.)


def normalize(original, prediction, groups):
    mass = np.bincount(groups, weights=original)
    total = np.bincount(groups, weights=prediction)
    if np.any((mass > 0.) != (total > 0.)):
        raise ValueError('Model changed fold support.')
    scale = np.divide(mass, total, out=np.ones_like(mass), where=mass > 0.)
    result = prediction * scale[groups]
    np.testing.assert_allclose(np.bincount(groups, weights=result), mass, rtol=1.e-12, atol=1.e-14)
    return result


def extract(panel, gene, table, cb, y, profiles, folds):
    group = np.full(len(cb), -1, dtype=int)
    for i, f in enumerate(folds):
        group[f.ids] = i
    if np.any(group < 0):
        raise ValueError('Missing fold assignment.')
    np.testing.assert_allclose(cb.OCNany2spe, y.sum(axis=1), rtol=1.e-9, atol=1.e-12)
    out = {col: cb[col].to_numpy() for col in ['dist_bl', 'OCNany2spe', 'OCSany2spe', 'codon_ECS', 'ECSany2spe']}
    for label in BASES:
        profile = profiles[label]
        fixed = dict(selections(table, panel, gene, label))['VAP']
        x = np.zeros((len(cb), len(NAMES)))
        tilted = np.zeros(len(cb))
        original = profile.sum(axis=1)
        for f in folds:
            b = profile[f.ids]
            x[f.ids] = expected(b, f.active, f.x[:, :len(NAMES)])
            tilted[f.ids] = (b * np.where(f.active, np.exp(f.x @ fixed), 1.)).sum(axis=1)
        if not np.isfinite(x).all() or np.abs(x).max() > .5 + 1.e-12:
            raise ValueError('Weighted rank lies outside the supported range.')
        out[label] = original
        out[label + '_x'] = x
        out[label + '_fixed'] = normalize(original, tilted, group)
    return dict(panel=panel, gene=gene, group=group, **out)


def prepare(panel, fits, out, resume=False, available=False):
    table = pd.read_table(HERE / 'weights.tsv', converters={name: float for name in COLUMNS})
    genes, coords = registry(panel)
    out.mkdir(exist_ok=resume or available)
    for gene in genes:
        root = fits / gene
        path = out / (gene + '.npz')
        if available and not (root / 'complete').is_file():
            continue
        if not path.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                arrays = extract(panel, gene, table, *data(root, coords))
                np.savez_compressed(Path(tmp) / path.name, **arrays)
                (Path(tmp) / path.name).replace(path)
        with np.load(path, allow_pickle=False) as record:
            if (str(record['panel']), str(record['gene'])) != (panel, gene):
                raise ValueError('Conflicting study inputs.')
            print(gene, len(record['group']), 'held-out pairs', flush=True)


def inputs(panel, root):
    genes, _ = registry(panel)
    records = {}
    for gene in genes:
        with np.load(root / (gene + '.npz'), allow_pickle=False) as raw:
            if (str(raw['panel']), str(raw['gene'])) != (panel, gene):
                raise ValueError('Conflicting panel or gene.')
            records[gene] = {k: raw[k] for k in raw}
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('files', type=Path)
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    prepare(args.panel, args.files.resolve(), args.out.resolve(), args.resume, args.available)
