"""Fit the nonmammalian sequences or the separate replication panel on each induced topology."""
import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from fit import fit
from fit_quality import quality

HERE = Path(__file__).resolve().parent


def refit(source, out, jobs, resume, *, replication=False):
    registry = HERE.parent / 'ancestral_replication' if replication else HERE
    if (registry / 'manifest.tsv').read_bytes() != (source / 'manifest.tsv').read_bytes():
        raise ValueError('Expected the fixed sample.')
    manifest = pd.read_table(source / 'manifest.tsv')
    selected = manifest[manifest.status == 'included']
    for row in selected.itertuples():
        for kind, suffix in [('tree', '.nwk'), ('alignment', '.fa'), ('contacts', '.tsv')]:
            contents = (source / row.gene / (kind + suffix)).read_bytes()
            if hashlib.sha256(contents).hexdigest() != getattr(row, kind + '_sha256'):
                raise ValueError(f'Changed {kind} in {row.gene}.')
    fit(source, out, None, 'ECMK07+F+R4', resume, jobs, first_seed=347101 if replication else 247101,
        seed_order=manifest.gene if replication else None)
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
    parser.add_argument('--replication', action='store_true', help='Use the separate sample of mammalian proteins.')
    args = parser.parse_args()
    refit(args.source.resolve(), args.out.resolve(), args.jobs, args.resume, replication=args.replication)
