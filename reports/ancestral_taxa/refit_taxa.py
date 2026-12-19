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


def refit(source, out, jobs, resume, *, replication=False, nonmammal_replication=False, next_sample=False,
          nonmammal_validation=False, confirmation=False):
    if sum((replication, nonmammal_replication, next_sample, nonmammal_validation, confirmation)) > 1:
        raise ValueError('Select one input panel.')
    additional = HERE.parent / 'ancestral_replication'
    registry = additional if replication else HERE
    if nonmammal_replication:
        registry = additional / 'nonmammals'
    validation = HERE.parent / 'ancestral_structure' / 'validation'
    if next_sample or nonmammal_validation:
        registry = validation / 'nonmammals' if nonmammal_validation else validation
    if confirmation:
        registry = validation.parent / 'confirmation'
    if (registry / 'manifest.tsv').read_bytes() != (source / 'manifest.tsv').read_bytes():
        raise ValueError('Expected the fixed sample.')
    manifest = pd.read_table(source / 'manifest.tsv')
    selected = manifest[manifest.status == 'included']
    for row in selected.itertuples():
        for kind, suffix in [('tree', '.nwk'), ('alignment', '.fa'), ('contacts', '.tsv')]:
            contents = (source / row.gene / (kind + suffix)).read_bytes()
            if hashlib.sha256(contents).hexdigest() != getattr(row, kind + '_sha256'):
                raise ValueError(f'Changed {kind} in {row.gene}.')
    order = manifest.gene if replication else None
    first = 347101 if replication else 247101
    if nonmammal_replication:
        first = 447101
        order = pd.read_table(additional / 'manifest.tsv').gene
    if next_sample:
        first = 547101
        order = manifest.gene
    if nonmammal_validation:
        first = 647101
        order = pd.read_table(validation / 'manifest.tsv').gene
    if confirmation:
        first = 747101
        order = manifest.gene
    fit(source, out, None, 'ECMK07+F+R4', resume, jobs, first_seed=first, seed_order=order)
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
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument('--replication', action='store_true', help='Use the separate sample of mammalian proteins.')
    panel.add_argument('--nonmammal-replication', action='store_true',
                       help='Use the nonmammalian sequences of the separate sample of proteins.')
    panel.add_argument('--next-sample', action='store_true', help='Use the next 96 screened mammalian proteins.')
    panel.add_argument('--confirmation', action='store_true', help='Use the final 48 mammalian candidates.')
    panel.add_argument('--nonmammal-validation', action='store_true',
                       help='Use the nonmammalian sequences of the validation sample.')
    args = parser.parse_args()
    refit(args.source.resolve(), args.out.resolve(), args.jobs, args.resume, replication=args.replication,
          nonmammal_replication=args.nonmammal_replication, next_sample=args.next_sample,
          nonmammal_validation=args.nonmammal_validation, confirmation=args.confirmation)
