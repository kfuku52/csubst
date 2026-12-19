"""Fit the nonmammalian sequences on their own induced topology."""
import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from fit import fit
from fit_quality import quality

HERE = Path(__file__).resolve().parent


def refit(source, out, jobs, resume):
    if (HERE / 'manifest.tsv').read_bytes() != (source / 'manifest.tsv').read_bytes():
        raise ValueError('Expected the fixed taxon selection.')
    manifest = pd.read_table(source / 'manifest.tsv')
    selected = manifest[manifest.status == 'included']
    for row in selected.itertuples():
        for kind, suffix in [('tree', '.nwk'), ('alignment', '.fa'), ('contacts', '.tsv')]:
            contents = (source / row.gene / (kind + suffix)).read_bytes()
            if hashlib.sha256(contents).hexdigest() != getattr(row, kind + '_sha256'):
                raise ValueError(f'Changed {kind} in {row.gene}.')
    fit(source, out, None, 'ECMK07+F+R4', resume, jobs, first_seed=247101)
    records = [quality(out / row.gene, row) for row in selected.itertuples()]
    table = pd.DataFrame(records)
    table.to_csv(out / 'quality.tsv', sep='\t', index=False, float_format='%.10g')
    print(len(table), 'refits verified,', (table.warning_lines > 0).sum(), 'with underflow warnings.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    refit(args.source.resolve(), args.out.resolve(), args.jobs, args.resume)
