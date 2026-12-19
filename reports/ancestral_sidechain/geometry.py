"""Map side-chain atom sets and assign distinct sequence-separation matched noncontacts."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_coupling'))
from reference import read_chain, map_chain

REPORTS = Path(__file__).resolve().parents[1]
MAPS = ('side', 'alpha', 'linear', 'matched', 'random')
BACKBONE = {'N', 'CA', 'C', 'O', 'OXT'}


def sidechain(residue):
    if residue.resname == 'GLY':
        return [residue['CA']]
    return [atom for atom in residue if atom.name not in BACKBONE and atom.element.strip().upper() not in ('H', 'D')]


def atoms(path, chain, reference, alignment):
    records = [item for item in SeqIO.parse(alignment, 'fasta') if item.id == reference]
    tip, = records
    protein = str(tip.seq.translate(gap='-'))
    residues = read_chain(path, chain)
    contacts, mapping, _ = map_chain(protein, residues)
    lookup = {(r.id[1], r.id[2].strip() or '.'): r for r in residues}
    if len(lookup) != len(residues):
        raise ValueError('Non-unique residue numbering.')
    selected = [lookup[r.residue, r.insertion] for r in mapping.itertuples()]
    sites = mapping.site.to_numpy(dtype=int) - 1
    xyz = np.stack([r['CA'].coord for r in selected])
    ca_hash = hashlib.sha256(sites.astype('<i4').tobytes() + xyz.astype('<f4').tobytes()).hexdigest()
    digest = hashlib.sha256()
    atom_id, coords = [], []
    for i, residue in zip(sites, selected, strict=True):
        for atom in sorted(sidechain(residue), key=lambda a: a.name):
            digest.update(f'{i} {residue.resname} {atom.name}\n'.encode('ascii'))
            digest.update(atom.coord.astype('<f4').tobytes())
            atom_id.append(i)
            coords.append(atom.coord)
    if not coords or not np.isfinite(coords).all():
        raise ValueError('Invalid side-chain coordinates.')
    return (len(protein), sites, xyz, np.array(atom_id), np.stack(coords), contacts,
            dict(ca_sha256=ca_hash, atom_sha256=digest.hexdigest(), atoms=len(atom_id)))


def contact_maps(length, sites, xyz, atom_ids, coords):
    available = np.unique(atom_ids)
    candidates = np.zeros(length, dtype=bool)
    candidates[available] = True
    nonlocal_pairs = np.abs(np.subtract.outer(np.arange(length), np.arange(length))) > 2
    ok = nonlocal_pairs & candidates[None, :] & candidates[:, None]
    alpha = np.zeros_like(ok)
    alpha[np.ix_(sites, sites)] = cdist(xyz, xyz) <= 8.
    alpha &= ok
    a, b = cKDTree(coords).query_pairs(4.5, output_type='ndarray').T
    side = np.zeros_like(ok)
    side[atom_ids[a], atom_ids[b]] = True
    side = (side | side.T) & ok
    return side, alpha, ok


def controls(side, alpha, ok):
    rng = np.random.default_rng(45286)
    degree = alpha.sum(axis=1)
    maps = {k: np.zeros_like(side) for k in MAPS}
    maps.update(side=side, alpha=alpha)
    diagnostics = []
    for i, n in enumerate(side.sum(axis=1)):
        if not n:
            continue
        neighbors = np.flatnonzero(side[i])
        other = np.flatnonzero(ok[i] & ~side[i] & ~alpha[i])
        if n > len(other):
            raise ValueError('Insufficient noncontacts for the matched control.')
        separation = np.abs(np.arange(len(side)) - i)
        cost = np.abs(separation[neighbors, None] - separation[None, other])
        degree_cost = np.abs(degree[neighbors, None] - degree[None, other])
        # A one-codon difference in the primary cost dominates every possible tie breaker.
        primary = int(n) * int(degree.max()) + 1
        j, k = linear_sum_assignment(primary * cost + degree_cost)
        maps['matched'][i, other[k]] = True
        maps['random'][i, rng.choice(other, size=n, replace=False)] = True
        linear = np.flatnonzero(ok[i])
        maps['linear'][i, linear[np.argsort(separation[linear], kind='stable')[:n]]] = True
        diagnostics.extend(zip(cost[j, k], degree_cost[j, k], strict=True))
    for name, matrix in maps.items():
        if (matrix & ~ok).any():
            raise ValueError('Ineligible position used for comparisons.')
        if name != 'alpha':
            np.testing.assert_array_equal(matrix.sum(axis=1), side.sum(axis=1))
        if name in ('random', 'matched') and (matrix & (side | alpha)).any():
            raise ValueError('Selected a contact for an outside control.')
    if not diagnostics:
        raise ValueError('No side-chain contacts.')
    difference, degrees = np.asarray(diagnostics).T
    summary = dict(side=int(side.sum() // 2), alpha=int(alpha.sum() // 2), both=int((side & alpha).sum() // 2),
                   support=int((side.any(axis=1) & alpha.any(axis=1)).sum()),
                   mean_sep_error=difference.mean(), exact_sep=(difference == 0).mean(),
                   mean_degree_error=degrees.mean())
    return maps, summary


def prepare(gene, pdb, chain, reference, alignment, table, out, expected_hash=None):
    length, sites, xyz, atom_id, coords, contacts, hashes = atoms(pdb, chain, reference, alignment)
    if expected_hash is not None and hashes['ca_sha256'] != expected_hash:
        raise ValueError(f'Cα mismatch for {gene}.')
    np.testing.assert_allclose(contacts, pd.read_table(table), rtol=0., atol=5.01e-9)
    graphs, summary = controls(*contact_maps(length, sites, xyz, atom_id, coords))
    np.savez_compressed(out / f'{gene}.npz', **graphs)
    return dict(gene=gene, codons=length, ca_sites=len(sites), side_sites=len(np.unique(atom_id)), **hashes, **summary)


def run(raw, inputs, out, pepc=None):
    out.mkdir()
    results = []
    if pepc:
        # The repository's PGK backbone fixture omits atoms past Cβ.
        for name, path, tip in [('PEPC', pepc, 'Flaveria_australasica_Z25853'),
                                 ('PGK', raw / 'models/2X15.cif.gz', 'Homo_sapiens_ENSG00000102144')]:
            results.append(prepare(name, path, 'A', tip, inputs / name / 'tips.fa',
                                   inputs / name / 'contacts.tsv', out))
    else:
        table = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv', dtype=str, keep_default_na=False)
        for row in table[table.status == 'included'].itertuples():
            root = inputs / row.gene
            results.append(prepare(row.gene, raw / 'models' / f'{row.pdb}.cif.gz', row.chain, 'hg38',
                                   root / 'alignment.fa', root / 'contacts.tsv', out, row.coordinate_sha256))
    pd.DataFrame(results).to_csv(out / 'geometry.tsv', sep='\t', index=False, float_format='%.10g')
    print('Reproduced the original Cα maps and prepared', len(results), 'sets of neighborhoods.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--control-pepc', type=Path, help='Prepare PEPC and PGK controls, using this PEPC PDB file.')
    args = parser.parse_args()
    run(args.raw, args.inputs, args.out, args.control_pepc)
