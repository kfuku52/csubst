"""Fit shared changes of slope on the enzyme folds, with and without each gene."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from varying import MODELS, NAMES, SMOOTH, Background, coefficients

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_composition'))
from all_sites import BASES, KEY, calibrate, coordinates, counts, divergence, parent_distance, structural, unmasked_fold
from predict_shrinkage import SAMPLES, setup

HERE = Path(__file__).resolve().parent
COMP = HERE.parent / 'ancestral_composition'
PANELS = [*SAMPLES, 'validation']
SLOPES = HERE / 'varying_weights.tsv'
SMOOTH_SLOPES = HERE / 'smooth_weights.tsv'
FIELDS = ['s', *['u_' + i for i in NAMES], *['h_' + i + j for i in NAMES for j in NAMES]]


def sample(panel):
    if panel == 'validation':
        data = pd.read_table(HERE / 'validation' / 'manifest.tsv').set_index('gene')
        return sorted(data.index[data.status == 'included']), data
    return setup(panel)


def fingerprint(files):
    sha = hashlib.sha256()
    for file in files:
        sha.update(hashlib.sha256(file.read_bytes()).digest())
    return sha.hexdigest()


def signature():
    return fingerprint([HERE / 'varying.py', Path(__file__), COMP / 'all_sites.py',
                        COMP / 'compose.py', HERE.parent / 'ancestral_neighborhood' / 'calibration.py'])


def inputs(root, coords):
    cb, y, primary, parent = counts(root)
    tv, valid = parent_distance(parent, cb[KEY].to_numpy())
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    return cb, y, primary, parent, tv, valid, g, mapping


def partitions(cb, tv, valid, mapping):
    jobs = cb[['fold_a', 'fold_b']].to_numpy()
    pairs = cb[KEY].to_numpy()
    for job in np.unique(jobs, axis=0):
        train = ~np.isin(jobs, job).any(axis=1)
        test = (jobs == job).all(axis=1)
        if not train.any() or np.isin(pairs[train], pairs[test]).any():
            raise ValueError('Invalid branch partition.')
        yield job, train, unmasked_fold(tv, valid, train, test, mapping)


def fit(y, b, g, x, train):
    yb, bb, gb = y[train], b[train], g[train]
    constant = calibrate(yb, bb, [gb])
    bg = Background.prepare(constant.beta[0], x, bb, gb)
    u, h = bg.moments(yb)
    return constant, bg, u, h


def fold_rows(root, coords):
    cb, y, primary, _, tv, valid, g, mapping = inputs(root, coords)
    for job, train, f in partitions(cb, tv, valid, mapping):
        for label, b in primary.items():
            _, bg, u, h = fit(y, b, g, f.x, train)
            yield dict(dataset=root.name, baseline=label, fold_a=job[0], fold_b=job[1],
                       train=train.sum(), test=len(f.ids), **dict(zip(FIELDS, [bg.s, *u, *h.ravel()], strict=True)))


def combine(data, genes, *, smooth=False):
    blocks = data.groupby(['dataset', 'baseline'])[FIELDS].mean()
    if (set(blocks.index) != set(pd.MultiIndex.from_product([genes, BASES]))
            or data.duplicated(['dataset', 'baseline', 'fold_a', 'fold_b']).any()
            or not np.isfinite(data[FIELDS]).all().all()):
        raise ValueError('Incomplete or invalid enzyme statistics.')
    for label in BASES:
        rows = blocks.xs(label, level='baseline')
        for omit in ['none', *genes]:
            kept = rows if omit == 'none' else rows.drop(index=omit)
            values = kept.mean().to_numpy()
            n = len(NAMES)
            u, h = values[1:n+1], values[n+1:].reshape(n, n)
            np.testing.assert_allclose(h, h.T, rtol=1.e-12, atol=1.e-14)
            for model in (SMOOTH if smooth else MODELS):
                theta = coefficients(u, h, model, smooth=smooth)
                yield dict(baseline=label, heldout=omit, model=model, genes=len(kept),
                           **dict(zip(NAMES, theta, strict=True)))


def load_weights(omit, path=SLOPES, *, smooth=False):
    frame = pd.read_table(path, converters={k: float for k in NAMES})
    result = {}
    for label in BASES:
        subset = frame[(frame.heldout == omit) & (frame.baseline == label)]
        if sorted(subset.model) != sorted(SMOOTH if smooth else MODELS):
            raise ValueError('Missing varying-slope fit.')
        result[label] = {}
        for row in subset.itertuples():
            theta = np.array([getattr(row, key) for key in NAMES])
            if (np.abs(theta).sum() > 1. + 1.e-11 or not np.isfinite(theta).all()
                    or any(t != 0. for k, t in zip(NAMES, theta, strict=True) if k not in row.model)):
                raise ValueError('Incorrect slope coefficients.')
            result[label][row.model] = theta
    return result


def train(options):
    genes, coords = sample('enzymes')
    out, root = options.out.resolve(), options.fits.resolve()
    out.mkdir(exist_ok=options.resume)
    source = out / 'source.txt'
    if not options.resume:
        source.write_text(signature() + '\n')
    if source.read_text().strip() != signature():
        raise ValueError('Different training procedure.')
    frames = []
    for gene in genes:
        path = out / (gene + '.tsv')
        if not path.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), path.with_suffix('.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                frame = pd.DataFrame(fold_rows(root / gene, coords))
                target = Path(tmp) / path.name
                frame.to_csv(target, sep='\t', index=False, float_format='%.17g')
                target.replace(path)
        rows = pd.read_table(path, converters={k: float for k in FIELDS})
        if set(rows.dataset) != {gene} or set(rows.groupby('baseline').size()) != {15}:
            raise ValueError('Wrong gene or incomplete partition.')
        frames.append(rows)
        print(gene, 'ready', flush=True)
    data = pd.concat(frames, ignore_index=True)
    for smooth, output in [(False, SLOPES), (True, SMOOTH_SLOPES)]:
        fits = pd.DataFrame(combine(data, genes, smooth=smooth))
        weights = out / output.name
        fits.to_csv(weights, sep='\t', index=False, float_format='%.17g')
        for name in ['none', *genes]:
            load_weights(name, weights, smooth=smooth)
        print(len(data), 'backgrounds,', len(fits), 'coefficient vectors in', output.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--resume', action='store_true')
    train(parser.parse_args())
