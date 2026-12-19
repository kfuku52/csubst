"""Compare both choices of global decay at both choices of direct-pair strength."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from strength_grid import DIRECT, EXTRA, estimates
from all_sites import KEY, counts, divergence, parent_distance, structural, unmasked_fold
from predict_shrinkage import BASES, HERE, SAMPLES, coordinates, setup, weights_for
from evaluate_all_sites import CHECK, QUARTILES, contrast, dispersion, validate
from scores import score

LINKS = [('local_', ''), ('damped_', 'slope_'), ('slope_', ''), ('damped_', 'local_')]
TESTS = [(a + m, b + m) for m in DIRECT for a, b in LINKS]
TESTS += [(k + 'pair_VAP', k + 'pair_VA') for k in ['local_', 'slope_']]
FIXED = ['global', 'damped_global', *DIRECT, *['damped_' + m for m in DIRECT]]
KEYS = ['dataset', 'baseline', 'model']


def compute(root, panel, coords):
    cb, y, primary, parent = counts(root)
    pairs, jobs = cb[KEY].to_numpy(), cb[['fold_a', 'fold_b']].to_numpy()
    tv, valid = parent_distance(parent, pairs)
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    weights = weights_for(root.name, panel)
    methods = FIXED + EXTRA
    band = np.searchsorted(cb.dist_bl.quantile([.25, .5, .75]).to_numpy(), cb.dist_bl)
    for label in BASES:
        b = primary[label]
        arrays = {label: b.sum(axis=1)}
        for key in methods:
            for suffix in ['', ':allocation']:
                arrays[label + ':' + key + suffix] = np.full(len(y), np.nan)
        for job in np.unique(jobs, axis=0):
            train = ~np.isin(jobs, job).any(axis=1)
            test = (jobs == job).all(axis=1)
            if not train.any() or np.isin(pairs[test], pairs[train]).any():
                raise ValueError('Invalid training pairs.')
            fold = unmasked_fold(tv, valid, train, test, mapping)
            values, gains, _ = estimates(y, b, g, valid, train, fold, weights[label])
            for key in methods:
                arrays[label + ':' + key][test] = values[key]
                arrays[label + ':' + key + ':allocation'][test] = gains[key]
        frame = cb.assign(**arrays)
        for key in methods:
            row = score(frame, band, label, key)
            yield dict(panel=panel, dataset=root.name, **row, joint_gain=row['count_gain'] + row['allocation_gain'])


def verify(frame, previous, panel, genes):
    a, b = [t[t.model.isin(FIXED)].set_index(KEYS)[CHECK].sort_index() for t in (frame, previous)]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1.e-9, atol=1.e-12)
    for prefix, extra in [('', 'local_'), ('damped_', 'slope_')]:
        models = [prefix + 'global', *(p + m for p in [prefix, extra] for m in DIRECT)]
        df = frame[frame.model.isin(models)]
        validate(df, panel, genes, methods=models)
        for _, block in df.groupby(KEYS[:2]):
            np.testing.assert_allclose(block.allocation_gain, block.allocation_gain.iloc[0], atol=1.e-12)
    q = frame[QUARTILES].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    return frame.assign(profile_rms=dispersion(logs)[:, 0])


def run(args):
    old = pd.read_table(HERE / 'shrink_genes.tsv')
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    extra, tests = [], []
    for panel in SAMPLES:
        genes, coords = setup(panel)
        tables = []
        source = getattr(args, panel).resolve()
        for gene in genes:
            file = out / f'{panel}-{gene}.tsv'
            if not file.exists():
                with TemporaryDirectory(dir=out) as tmp, chdir(tmp), file.with_suffix('.log').open('w') as log, \
                        redirect_stdout(log), redirect_stderr(log):
                    data = pd.DataFrame(compute(source / gene, panel, coords))
                    dest = Path(tmp) / file.name
                    data.to_csv(dest, sep='\t', index=False, float_format='%.17g', na_rep='NA')
                    dest.replace(file)
            tables.append(pd.read_table(file))
            print(panel, gene, 'ready', flush=True)
        rows = verify(pd.concat(tables), old[old.panel == panel], panel, genes)
        extra.append(rows[rows.model.isin(EXTRA)])
        tests.append(pd.DataFrame(contrast(rows, genes, TESTS)).assign(panel=panel))
    for name, data in [('genes', extra), ('contrasts', tests)]:
        frame = pd.concat(data)
        frame = frame[['panel', *frame.columns.drop('panel')]]
        frame.to_csv(out / ('crossed_' + name + '.tsv'), sep='\t', index=False, float_format='%.10g', na_rep='NA')
        print(name, len(frame), 'rows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in [*SAMPLES, 'out']:
        cli.add_argument(field, type=Path)
    cli.add_argument('--resume', action='store_true')
    run(cli.parse_args())
