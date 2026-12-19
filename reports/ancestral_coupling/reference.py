"""Read a Cα contact table or map one PDB/mmCIF chain to a coding alignment."""
import gzip
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
from calibration import neighborhood_maps

COLUMNS = ['site_a', 'site_b', 'angstrom']


def validate(edges, sites):
    if not set(COLUMNS).issubset(edges.columns):
        raise ValueError(f'Contact table needs columns {COLUMNS}.')
    data = edges[COLUMNS].apply(pd.to_numeric, errors='raise').copy()
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError('The contact table must contain finite values.')
    for key in COLUMNS[:2]:
        if (data[key] % 1 != 0).any() or (data[key] < 1).any() or (data[key] > sites).any():
            raise ValueError(f'{key} must contain 1-based codon indices between 1 and {sites}.')
        data[key] = data[key].astype(int)
    if not neighborhood_maps(sites, data)['contact'].nnz:
        raise ValueError('No 8 Å contacts with an alignment separation greater than two codons.')
    return data.sort_values(COLUMNS[:2]).reset_index(drop=True)


def read_chain(path, chain):
    suffix = path.with_suffix('').suffix if path.suffix.lower() == '.gz' else path.suffix
    opener = gzip.open if path.suffix.lower() == '.gz' else open
    if suffix.lower() in ('.cif', '.mmcif'):
        parser = MMCIFParser(QUIET=True)
    elif suffix.lower() in ('.pdb', '.ent'):
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError('Use a PDB or mmCIF structure, optionally gzip compressed.')
    with opener(path, 'rt') as f:
        model = parser.get_structure('chain', f)[0]
    if chain not in model:
        raise ValueError(f'Unknown chain {chain}. Available chains: {list(model.child_dict)}')
    residues = [r for r in model[chain] if (r.id[0] == ' ' or r.resname == 'MSE') and 'CA' in r]
    if len(residues) < 2:
        raise ValueError('The chain needs at least two resolved alpha carbons.')
    return residues


def map_chain(sequence, residues, *, include_coordinates=False):
    columns = np.flatnonzero(np.array(list(sequence)) != '-')
    protein = sequence.replace('-', '')
    if not protein:
        raise ValueError('The reference tip has no residues.')
    reference = ''.join(seq1(r.resname, custom_map={'MSE': 'M'}) for r in residues)
    align = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                                  open_gap_score=-5, extend_gap_score=-.2)
    indices = align.align(protein, reference)[0].indices
    i, j = indices[:, (indices >= 0).all(axis=0)]
    if not len(i):
        raise ValueError('The structure could not be mapped to the alignment.')
    mapping = pd.DataFrame(dict(site=columns[i] + 1, tip_aa=[protein[k] for k in i],
                                structure_aa=[reference[k] for k in j],
                                residue=[residues[k].id[1] for k in j],
                                insertion=[residues[k].id[2].strip() or '.' for k in j]))
    identity = float((mapping.tip_aa == mapping.structure_aa).mean())
    coverage = len(i) / len(protein)
    coords = np.array([residues[k]['CA'].coord for k in j])
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite coordinates.')
    if include_coordinates:
        mapping[['ca_x', 'ca_y', 'ca_z']] = coords
    distance = cdist(coords, coords)
    a, b = np.nonzero(np.triu(distance <= 8., k=1))
    contacts = pd.DataFrame(dict(site_a=columns[i[a]] + 1, site_b=columns[i[b]] + 1, angstrom=distance[a, b]))
    return contacts, mapping, dict(coverage=coverage, identity=identity, mapped=len(i))


def read_alignment(path):
    with open(path) as handle:
        records = list(SeqIO.parse(handle, 'fasta'))
    lengths = {len(r) for r in records}
    if len(lengths) != 1 or len(records[0]) == 0 or len(records[0]) % 3:
        raise ValueError('Use an equal-length coding FASTA alignment of whole codons.')
    if len(set(r.id for r in records)) != len(records):
        raise ValueError('Duplicate FASTA identifiers.')
    return records, len(records[0]) // 3


def map_structure(args, records, info, *, include_coordinates=False):
    ref = [r for r in records if r.id == args.reference_tip]
    if len(ref) != 1:
        raise ValueError('Supply --reference_tip matching a unique FASTA identifier.')
    sequence = str(ref[0].seq.translate(gap='-'))
    residues = read_chain(args.structure_file, args.chain)
    edges, mapping, alignment = map_chain(sequence, residues, include_coordinates=include_coordinates)
    info.update(alignment, chain=args.chain, tip=args.reference_tip)
    if alignment['coverage'] < .8 or alignment['identity'] < .95:
        info['warnings'].append('Inspect the structure mapping. Coverage is below 80% or identity below 95%.')
    return edges, mapping


def read_contacts(args):
    records, sites = read_alignment(args.alignment_file)
    info = dict(sites=sites, warnings=[])
    mapping = None
    if args.contact_file is not None:
        edges = pd.read_table(args.contact_file)
    else:
        edges, mapping = map_structure(args, records, info, include_coordinates=getattr(args, 'site_background', False))
    result = validate(edges, sites)
    info['nonlocal_contacts'] = int((result.site_b - result.site_a > 2).sum())
    return result, mapping, info
