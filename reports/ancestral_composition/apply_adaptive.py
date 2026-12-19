"""Apply both shrinkage rules without exposing any focal response to the fits."""
import argparse
from collections import defaultdict
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from adaptive import DIRECTIONS, METHODS, Strength
from compose import BASES, COLUMNS, HERE, data, registry
from predict_composition import selections
from conditional import PANELS
from coupling import allocation_gain
from scores import score

FIXED = ['none', *DIRECTIONS]


class Predictions:
    def __init__(self, gene, panel, table):
        self.gene = gene
        self.panel = panel
        self.parameters = {key: dict(selections(table, panel, gene, key)) for key in BASES}
        self.rows = defaultdict(list)
        self.strengths = []

    def collect(self, label, job, fold, train_y, train_base, mask, base, observed):
        row = pd.DataFrame(index=fold.ids)
        row[label] = base.sum(axis=1)
        for name in DIRECTIONS:
            z = fold.x @ self.parameters[label][name]
            strength = Strength.fit(train_y, train_base, z, mask)
            joint, split = strength.apply(base, z, fold.active)
            fixed, _ = Strength(1., 1.).apply(base, z, fold.active)
            self.strengths.append(dict(dataset=self.gene, panel=self.panel, baseline=label, model=name,
                                       fold_a=job[0], fold_b=job[1], train_pairs=len(train_y), pairs=len(base),
                                       training_mass=train_y.sum(), t=strength.site, u=strength.pair))
            for key, pred in [(name, fixed), ('joint_' + name, joint), ('split_' + name, split)]:
                np.testing.assert_allclose(pred.sum(), base.sum(), rtol=1.e-12, atol=1.e-14)
                col = label + ':' + key
                row[col] = pred.sum(axis=1)
                row[col + ':allocation'] = allocation_gain(observed, base, pred)
            np.testing.assert_allclose(row[label + ':joint_' + name + ':allocation'],
                                       row[label + ':split_' + name + ':allocation'], atol=1.e-12, equal_nan=True)
            if not strength.pair:
                np.testing.assert_allclose(row[label], row[label + ':split_' + name], rtol=1.e-12, atol=1.e-14)
        self.rows[label].append(row)

    def scores(self, cb):
        band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
        results = []
        for label, rows in self.rows.items():
            joined = pd.concat(rows, verify_integrity=True).sort_index()
            np.testing.assert_array_equal(joined.index, cb.index)
            frame = cb.assign(**{k: joined[k] for k in joined})
            for key in [*FIXED, *METHODS]:
                row = score(frame, band, label, key)
                row['joint_gain'] = row['allocation_gain'] + row['count_gain']
                results.append(dict(dataset=self.gene, panel=self.panel, **row))
        return pd.DataFrame(results), pd.DataFrame(self.strengths)


def verify(result, reference, strengths, panel, gene):
    for data_set in [result, reference, strengths]:
        if set(data_set.panel) != {panel} or set(data_set.dataset) != {gene}:
            raise ValueError('Mismatched predictions.')
    cols = ['baseline', 'model']
    a = result[result.model.isin(FIXED)].set_index(cols).sort_index()
    b = reference[reference.model.isin(FIXED)].set_index(cols).sort_index()
    pd.testing.assert_frame_equal(a.sort_index(axis=1), b.sort_index(axis=1), check_exact=False,
                                  rtol=1.e-9, atol=1.e-12)
    if not (strengths[['t', 'u']].ge(0.) & strengths[['t', 'u']].le(1.)).all().all():
        raise ValueError('Invalid strength record.')
    if strengths.duplicated(cols + ['fold_a', 'fold_b']).any():
        raise ValueError('Duplicate folds.')
    for name, group in strengths.groupby(cols):
        if group.pairs.sum() != b.loc[name, 'pairs']:
            raise ValueError('Incorrect number of held-out pairs.')


def run(args):
    path = HERE / 'weights.tsv'
    table = pd.read_table(path, converters={c: float for c in COLUMNS})
    genes, coordinates = registry(args.panel)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.available or args.resume)
    record = out / 'input.txt'
    spec = args.panel + '\n' + hashlib.sha256(path.read_bytes()).hexdigest() + '\n'
    if record.exists() and record.read_text() != spec:
        raise ValueError('Incompatible resumable run.')
    if not record.exists():
        record.write_text(spec)
    results, strengths = [], []
    for gene in genes:
        prediction = out / (gene + '.tsv')
        fits = out / (gene + '.strengths.tsv')
        source = args.reference / prediction.name
        if args.available and not source.is_file():
            continue
        reference = pd.read_table(source)
        root = args.fits.resolve() / gene
        if not prediction.exists():
            study = Predictions(gene, args.panel, table)
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                frame = data(root, coordinates, on_fold=study.collect)[0]
                result, params = study.scores(frame)
                verify(result, reference, params, args.panel, gene)
                for target, content in [(fits, params), (prediction, result)]:
                    part = Path(tmp) / target.name
                    content.to_csv(part, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                    part.replace(target)
        result, params = pd.read_table(prediction), pd.read_table(fits)
        verify(result, reference, params, args.panel, gene)
        results.append(result)
        strengths.append(params)
        print(gene, len(params), 'background fits verified', flush=True)
    if len(results) == len(genes):
        for name, rows in [('genes', results), ('strengths', strengths)]:
            pd.concat(rows).to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.17g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    for field in ['fits', 'reference', 'out']:
        parser.add_argument(field, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--available', action='store_true')
    modes.add_argument('--resume', action='store_true')
    run(parser.parse_args())
