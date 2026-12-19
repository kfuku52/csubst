"""Map chain A to a named alignment tip without using any branch responses."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'reports/3di_pilot_20260910/references/PGK_2X15_A/reference.pdb'
PEPC_SHA256 = 'c246b2069721e3242169304cbfc4524b2a99747bd7b04a5342193f7d9325436e'


def map_sites(dataset, path, species):
    chain = PDBParser(QUIET=True).get_structure(dataset, path)[0]['A']
    residues = [r for r in chain if r.id[0] == ' ' and 'CA' in r]
    reference = ''.join(seq1(r.resname) for r in residues)
    coords = np.array([r['CA'].coord for r in residues])
    d = cdist(coords, coords)
    np.fill_diagonal(d, np.inf)
    # Use only the alpha carbons for prediction, even with a full atom model.
    values = {'wcn': (1. / d**2).sum(axis=1), 'degree': (d <= 8).sum(axis=1)}
    if dataset == 'PEPC':
        for r in list(chain):
            if r.id[0] != ' ':
                chain.detach_child(r.id)
        ShrakeRupley(n_points=200).compute(chain, level='R')
        values['area'] = np.array([r.sasa for r in residues])

    aligner = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-.2)
    candidates = []
    for record in SeqIO.parse(ROOT / f'csubst/dataset/{dataset}.alignment.fa', 'fasta'):
        if not record.id.startswith(species):
            continue
        seq = str(record.seq.translate(gap='-'))
        cols = np.flatnonzero(np.array(list(seq)) != '-')
        aln = aligner.align(seq.replace('-', ''), reference)[0]
        candidates.append((aln.score, record.id, seq, cols, aln))
    _, tip, seq, cols, aln = max(candidates)
    i, j = aln.indices[:, (aln.indices >= 0).all(axis=0)]
    sites = cols[i]
    matches = sum(seq[s] == reference[k] for s, k in zip(sites, j))
    print(dataset, tip, 'mapped', len(j), '/', len(seq), 'identical', matches, '/', len(j))
    assert matches / len(j) > .95 and len(j) / len(seq) > .9
    table = pd.DataFrame({'site': np.arange(1, len(seq) + 1)})
    for name, feature in values.items():
        table.loc[sites, name] = feature[j].astype(float)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    pepc = args.work / '3ZGE.pdb'
    assert hashlib.sha256(pepc.read_bytes()).hexdigest() == PEPC_SHA256
    for name, pdb, prefix in [('PEPC', pepc, 'Flaveria_'), ('PGK', REFERENCE, 'Homo_sapiens_')]:
        map_sites(name, pdb, prefix).to_csv(args.work / f'{name}.tsv', sep='\t', index=False,
                                             na_rep='NA', float_format='%.12g')
