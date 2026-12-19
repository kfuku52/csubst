"""Check the frozen candidate order, aligned identities, taxon filters and contact maps."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from scipy.spatial.distance import pdist, squareform

from select_proteins import ENZYMES, design, digest, identity, sample_options


def check_order(table, panel, *, next_sample=False, confirmation=False):
    _, count, preceding = design(next_sample, confirmation)
    candidates = table[table.status == 'candidate']
    assert len(candidates) == count
    assert all(candidates.maximum_identity < .4) and all(candidates.taxa >= 35)
    assert all(table[table.status == 'redundant'].maximum_identity >= .4)
    order = [digest('csubst-structure-1/' + x) for x in table.accession]
    assert order == sorted(set(order))
    columns = ['gene', 'accession', 'protein_sha256', 'transcript', 'taxa', 'sites']
    pd.testing.assert_frame_equal(candidates[columns].reset_index(drop=True), panel[columns], check_dtype=False)
    old = pd.read_table(ENZYMES / 'enzymes.tsv')
    assert set(panel.gene).isdisjoint([*old.gene, 'PGK1', 'PGK2'])
    assert set(panel.accession).isdisjoint(old.accession)
    for directory in preceding:
        previous = pd.read_table(directory / 'screen.tsv')
        for field in ('gene', 'accession', 'protein_sha256'):
            assert set(table[field]).isdisjoint(previous[field])
        assert digest('csubst-structure-1/' + previous.accession.iloc[-1]) < order[0]


def check_identity():
    a = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1, open_gap_score=-5, extend_gap_score=-.2)
    for x, y, matches in [('AAASV', 'AAASV', 5), ('AAASV', 'ASCSV', 3),
                          ('WWWRIVHM', 'WWWRIMMMVHM', 8), ('ASCR', 'LFKM', 0)]:
        np.testing.assert_allclose(identity(a, x, y), matches / min(len(x), len(y)))


def check_protein(row, source):
    folder = source / row.gene
    with (folder / 'alignment.fa').open() as handle:
        records = list(SeqIO.parse(handle, 'fasta'))
    assert len(set(r.id for r in records)) == len(records) == row.taxa
    ref, = [str(r.seq.translate()) for r in records if r.id == 'hg38']
    assert digest(ref) == row.protein_sha256 and len(ref) == row.sites
    for entry in records:
        protein = str(entry.seq.translate(gap='-'))
        assert set(protein) <= set('ACDEFGHIKLMNPQRSTVWY-') and len(protein) == len(ref)
        present = len(protein) - protein.count('-')
        assert present >= len(ref) * .95
        assert sum(a == b for a, b in zip(protein, ref, strict=True)) >= present * .75
    with np.load(folder / 'coordinates.npz', allow_pickle=False) as arrays:
        sites, xyz = arrays['sites'], arrays['xyz']
    assert len(sites) == row.mapped and row.mapped >= row.sites * .8
    assert np.all(np.diff(sites) > 0) and sites.min() >= 0 and sites.max() < row.sites
    assert .95 <= row.identity <= 1 and 0 < row.resolution <= 3.5
    distances = squareform(pdist(xyz))
    u, v = np.nonzero(np.triu(distances <= 8., 1))
    mapped = pd.read_table(folder / 'contacts.tsv')
    np.testing.assert_array_equal(mapped[['site_a', 'site_b']], np.stack([sites[u], sites[v]], axis=1) + 1)
    np.testing.assert_allclose(mapped.angstrom, distances[u, v], rtol=0., atol=5.01e-9)
    assert (mapped.site_b - mapped.site_a > 2).sum() == row.contacts
    for name in ['tree.nwk', 'alignment.fa', 'contacts.tsv']:
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == getattr(row, name.split('.')[0] + '_sha256')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    sample_options(parser)
    args = parser.parse_args()
    check_identity()
    registry, _, _ = design(args.next_sample, args.confirmation)
    assert (registry / 'manifest.tsv').read_bytes() == (args.source / 'manifest.tsv').read_bytes()
    panel = pd.read_table(registry / 'manifest.tsv')
    check_order(pd.read_table(registry / 'screen.tsv'), panel, next_sample=args.next_sample,
                confirmation=args.confirmation)
    for row in panel.itertuples():
        if row.status == 'included':
            check_protein(row, args.source)
        else:
            assert row.status == 'no_structure' and not (args.source / row.gene).exists()
    print('Verified', len(panel), 'decisions and', (panel.status == 'included').sum(), 'alignments and maps.')
