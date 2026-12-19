"""Recover the mapped alpha-carbon distances from the two prior reference chains."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'structure_prior'))
from features import PEPC_SHA256, REFERENCE, ROOT


def contacts(name, pdb, tip):
    chain = PDBParser(QUIET=True).get_structure(name, pdb)[0]['A']
    atoms = [r['CA'] for r in chain if r.id[0] == ' ' and 'CA' in r]
    sequence = ''.join(seq1(a.parent.resname) for a in atoms)
    align = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                                  open_gap_score=-5, extend_gap_score=-.2)
    fasta = ROOT / f'csubst/dataset/{name}.alignment.fa'
    record, = (r for r in SeqIO.parse(fasta, 'fasta') if r.id == tip)
    protein = str(record.seq.translate(gap='-'))
    cols = np.flatnonzero(np.array(list(protein)) != '-')
    indices = align.align(protein.replace('-', ''), sequence)[0].indices
    i, j = indices[:, (indices >= 0).all(axis=0)]
    sites = cols[i]
    xyz = np.array([atoms[k].coord for k in j])
    d = cdist(xyz, xyz)
    np.fill_diagonal(d, np.inf)
    ref = pd.read_table(ROOT / f'reports/structure_prior/{name}.tsv')
    np.testing.assert_array_equal(sites, np.flatnonzero(ref.wcn.notna()))
    np.testing.assert_allclose((1. / d**2).sum(axis=1), ref.wcn.iloc[sites], rtol=1.e-10)
    np.testing.assert_array_equal((d <= 8).sum(axis=1), ref.degree.iloc[sites])
    a, b = np.nonzero(np.triu(d <= 8, 1))
    return pd.DataFrame({'site_a': sites[a] + 1, 'site_b': sites[b] + 1, 'angstrom': d[a, b]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work
    pepc = work / '3ZGE.pdb'
    assert hashlib.sha256(pepc.read_bytes()).hexdigest() == PEPC_SHA256
    for name, pdb, tip in [('PEPC', pepc, 'Flaveria_australasica_Z25853'),
                           ('PGK', REFERENCE, 'Homo_sapiens_ENSG00000102144')]:
        edges = contacts(name, pdb, tip)
        print(name, len(edges), 'contacts,', (edges.site_b - edges.site_a > 2).sum(), 'nonlocal')
        edges.to_csv(work / f'{name}.contacts.tsv', sep='\t', index=False, float_format='%.8f')
