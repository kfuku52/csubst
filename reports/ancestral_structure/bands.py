"""Recover all four raw sums and actual distances on exactly the analyzed clade pairs."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_composition'))
from predict_shrinkage import BASES, SAMPLES, setup
from all_sites import counts

FIELDS = ['observed_n', 'observed_s', 'expected_n', 'expected_s']


def totals(table, panel, gene):
    cuts = table.dist_bl.quantile([.25, .5, .75]).to_numpy()
    band = np.searchsorted(cuts, table.dist_bl)
    for label in BASES:
        cols = ['OCNany2spe', 'OCSany2spe', *(['codon', 'codon_ECS'] if label == 'codon'
                                             else ['ECNany2spe', 'ECSany2spe'])]
        if not np.isfinite(table[cols]).all().all() or (table[cols] < 0.).any().any():
            raise ValueError('Nonfinite or negative count.')
        for q in range(4):
            data = table[band == q]
            n, s, e, es = data[cols].sum().to_numpy()
            value = (n * es) / (s * e) if min(s, e, es) > 0. else np.nan
            yield dict(panel=panel, dataset=gene, baseline=label, quartile=q+1, pairs=len(data),
                       minimum=data.dist_bl.min(), median=data.dist_bl.median(), maximum=data.dist_bl.max(),
                       observed_n=n, observed_s=s, expected_n=e, expected_s=es, omegaC=value)


def run(args):
    out = args.out.resolve()
    genes, _ = setup(args.panel)
    out.mkdir(exist_ok=args.resume)
    for gene in genes:
        source = (args.fits / gene).resolve()
        path = out / (gene + '.tsv')
        if path.exists():
            continue
        with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            cb = counts(source)[0]
            summary = pd.DataFrame(totals(cb, args.panel, gene))
            np.testing.assert_array_equal(summary.groupby('baseline').pairs.sum().to_numpy(), [len(cb)]*2)
            target = Path(tmp) / path.name
            summary.to_csv(target, sep='\t', index=False, na_rep='NA', float_format='%.17g')
            target.replace(path)
        print(gene, len(cb), 'pairs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=SAMPLES)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
