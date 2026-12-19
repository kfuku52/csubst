"""Test structure-independent eligibility and the incremental effect of mapped packing."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from all_sites import BASES, NAMES, expected, prepare, registry
from fit_all_sites import DIRECTIONS, OBJECTIVES, load_weights
from conditional import PANELS
from coupling import allocation_gain
from scores import score
from traits import normalize

METHODS = [key + '_' + term for key in OBJECTIVES for term in DIRECTIONS]


def moved(base, fold, weights):
    """Yield updated pair totals and, for site fits, the full conditional allocation."""
    ranks = fold.x[:, :len(NAMES)]
    original = base.sum(axis=1)
    average = expected(base, fold.active, ranks)
    group = np.zeros(len(base), dtype=int)
    for name, beta in weights.items():
        if name.startswith('site_'):
            z = ranks @ beta
            proposal = base * np.where(fold.active, np.exp(z), 1.)
            if proposal.sum():
                proposal *= base.sum() / proposal.sum()
            updated = proposal.sum(axis=1)
        elif name.startswith('pair_'):
            updated = normalize(original, original * np.exp(average @ beta), group)
            proposal = None
        else:
            raise ValueError('Unexpected likelihood.')
        np.testing.assert_allclose(updated.sum(), original.sum(), rtol=1.e-12, atol=1.e-14)
        np.testing.assert_array_equal(updated > 0., original > 0.)
        yield name, updated, proposal


def predict(y, profile, folds, weights):
    totals = {k: np.full(len(y), np.nan) for k in weights}
    gains = {k: np.zeros(len(y)) for k in weights}
    for fold in folds:
        ids = fold.ids
        for name, values, proposal in moved(profile[ids], fold, weights):
            totals[name][ids] = values
            if proposal is not None:
                gains[name][ids] = allocation_gain(y[ids], profile[ids], proposal)
    if not all(np.isfinite(v).all() for v in totals.values()):
        raise ValueError('Incomplete assignment of focal pairs.')
    return totals, gains


def evaluate(gene, panel, weights, cb, y, primary, profiles, folds, matched):
    band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
    for label in BASES:
        frame = cb.copy()
        frame[label] = primary[label].sum(axis=1)
        for key, model in [('matched', matched[label]), ('global', profiles[label])]:
            frame[label + ':' + key] = model.sum(axis=1)
            frame[label + ':' + key + ':allocation'] = allocation_gain(y, primary[label], model)
        count, gains = predict(y, profiles[label], folds, weights[label])
        for name in METHODS:
            col = label + ':' + name
            frame[col] = count[name]
            frame[col + ':allocation'] = gains[name] + frame[label + ':global:allocation']
        for name in ['none', 'matched', 'global', *METHODS]:
            row = score(frame, band, label, name)
            yield dict(dataset=gene, panel=panel, **row, joint_gain=row['count_gain'] + row['allocation_gain'])


def run(args):
    genes, registry_map = registry(args.panel)
    root, out = args.fits.resolve(), args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    source = out / 'settings.txt'
    text = args.panel + '\n' + hashlib.sha256(args.weights.read_bytes()).hexdigest() + '\n'
    if args.resume:
        if source.read_text() != text:
            raise ValueError('Mismatched panel or coefficients.')
    else:
        source.write_text(text)
    for gene in genes:
        file = out / (gene + '.tsv')
        if file.is_file():
            continue
        weights = load_weights(args.weights, None if args.panel == 'replication' else gene)
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            values = prepare(root / gene, registry_map, matched=True)
            table = pd.DataFrame(evaluate(gene, args.panel, weights, *values))
            del values
            target = Path(tmp) / file.name
            table.to_csv(target, sep='\t', na_rep='NA', index=False, float_format='%.17g')
            target.replace(file)
        print(gene, 'all-site estimates ready', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    for field in ['fits', 'weights', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
