"""Apply frozen site features to the held-out folds and separate pair and allocation gains."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compose import BASES, COLUMNS, MODELS, data, registry
from learn import LIMIT, indices
from relaxed import EXPANDED, NAMES, expanded, settings
from conditional import PANELS
from coupling import allocation_gain
from scores import score


def selections(table, panel, gene, base):
    omit = 'none' if panel == 'replication' else gene
    fitted = table[(table.heldout == omit) & (table.baseline == base)]
    extra = 'V1' in table
    names = NAMES if extra else COLUMNS
    if sorted(fitted.model) != sorted([*MODELS, *EXPANDED] if extra else MODELS):
        raise ValueError(f'Unexpected coefficient settings for {base} holding out {omit}')
    fixed = np.zeros(len(names))
    fixed[COLUMNS.index('Z')] = -1.
    yield 'fixed', fixed
    for row in fitted.itertuples():
        beta = np.array([getattr(row, k) for k in names])
        if row.model in EXPANDED:
            active, bounds, _ = settings(EXPANDED[row.model])
        else:
            active, bounds = indices(row.model), LIMIT
        if not np.isfinite(beta).all() or (np.abs(beta[active]) > bounds + 1.e-13).any():
            raise ValueError('Invalid coefficients.')
        if np.any(np.delete(beta, active)):
            raise ValueError('Unexpected active coefficients.')
        yield row.model, beta


def proposed(base, observed, folds, beta):
    pair_values = np.full(len(base), np.nan)
    allocation = np.full(len(base), np.nan)
    direct = 0.
    for f in folds:
        original, y = base[f.ids], observed[f.ids]
        z = np.where(f.active, f.x @ beta, 0.)
        raw = original * np.exp(z)
        scale = original.sum() / raw.sum() if raw.sum() > 0. else 1.
        updated = raw * scale
        pair_values[f.ids] = updated.sum(axis=1)
        allocation[f.ids] = allocation_gain(y, original, updated)
        direct += (y * z).sum() + y.sum() * np.log(scale)
        np.testing.assert_allclose(updated.sum(), original.sum(), rtol=1.e-12, atol=1.e-13)
    if not np.isfinite(pair_values).all():
        raise ValueError('Incomplete held-out predictions.')
    return pair_values, allocation, direct


def evaluate(gene, panel, table, frame, observed, profiles, folds):
    if 'V1' in table:
        folds = expanded(folds)
    band = np.searchsorted(frame.dist_bl.quantile([.25, .5, .75]).to_numpy(), frame.dist_bl)
    for label in BASES:
        profile = profiles[label]
        cb = frame.copy()
        cb[label] = profile.sum(axis=1)
        reference = score(cb, band, label, 'none')
        yield dict(dataset=gene, panel=panel, **reference, joint_gain=0.)
        for method, beta in selections(table, panel, gene, label):
            key = label + ':' + method
            totals, allocation, direct = proposed(profile, observed, folds, beta)
            cb[key], cb[key + ':allocation'] = totals, allocation
            values = score(cb, band, label, method)
            joint = values['count_gain'] + values['allocation_gain']
            if values['observed_n'] > 0 and np.isfinite(allocation).all():
                np.testing.assert_allclose(joint, direct / values['observed_n'], rtol=1.e-9, atol=1.e-12)
            np.testing.assert_allclose(values['expected_n'], reference['expected_n'], rtol=1.e-12, atol=1.e-13)
            yield dict(dataset=gene, panel=panel, **values, joint_gain=joint)


def verify(old, result):
    fields = ['pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s',
              'q1', 'q2', 'q3', 'q4', 'count_gain', 'allocation_gain']
    for model, control in [('none', 'none'), ('fixed', 'fold')]:
        a = result[result.model == model].set_index('baseline').loc[list(BASES), fields]
        b = old[old.model == control].set_index('baseline').loc[list(BASES), fields]
        np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-12, equal_nan=True)


def run(args):
    work = args.out.resolve()
    work.mkdir(exist_ok=args.resume or args.available)
    checksum = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    table = pd.read_table(args.weights, converters={name: float for name in COLUMNS})
    if args.relaxed:
        checksum += '\n' + hashlib.sha256(args.relaxed.read_bytes()).hexdigest()
        extra = pd.read_table(args.relaxed, converters={name: float for name in NAMES})
        for name in NAMES[len(COLUMNS):]:
            table[name] = 0.
        table = pd.concat([table, extra], ignore_index=True)
    spec = work / 'input.txt'
    assignment = args.panel + '\n' + checksum + '\n'
    if spec.exists() and spec.read_text() != assignment:
        raise ValueError('Cannot mix panels or frozen coefficient sets.')
    if not spec.exists():
        spec.write_text(assignment)
    genes, coords = registry(args.panel)
    rows = []
    for gene in genes:
        root = args.fits.resolve() / gene
        output = work / (gene + '.tsv')
        comparison = args.reference / output.name
        if args.available and not comparison.exists():
            continue
        old = pd.read_table(comparison)
        if set(old.panel) != {args.panel} or set(old.dataset) != {gene}:
            raise ValueError('Unexpected reference table.')
        if not output.exists():
            with TemporaryDirectory(dir=work) as tmp, chdir(tmp), (work / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                results = pd.DataFrame(evaluate(gene, args.panel, table, *data(root, coords)))
                verify(old, results)
                path = Path(tmp) / output.name
                results.to_csv(path, index=False, sep='\t', na_rep='NA', float_format='%.17g')
                path.replace(output)
        results = pd.read_table(output)
        verify(old, results)
        if set(results.dataset) != {gene} or set(results.panel) != {args.panel}:
            raise ValueError('Unexpected predictions.')
        rows.append(results)
        print(gene, 'frozen predictions verified.', flush=True)
    if len(rows) == len(genes):
        pd.concat(rows).to_csv(work / 'genes.tsv', sep='\t', na_rep='NA', float_format='%.17g', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    for field in ['fits', 'reference', 'weights', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--relaxed', type=Path, help='Also predict with wider and nonlinear V coefficients.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    run(parser.parse_args())
