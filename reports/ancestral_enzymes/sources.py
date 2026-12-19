"""Select aligned mammalian CDS by exact human protein match, then map reference coordinates."""
import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Data.CodonTable import unambiguous_dna_by_id
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist

from csubst import ete

HERE = Path(__file__).resolve().parent
UCSC = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/'
SOURCE = 'alignments/knownCanonical.multiz100way.protNuc.fa.gz'
ALIGNMENT_SHA = '36e0a2630c61a5c0748c77960c9ce04d5a596548ddf664e302778a192992d425'
TREE_SHA = '701bcf791520c8bf0ab577a1988d160f64715acb359bec84ec66817fb0d92a46'
TABLE = unambiguous_dna_by_id[1]
CODE = {**TABLE.forward_table, **dict.fromkeys(TABLE.stop_codons, '*')}


def fetch(url, path, *, allow_missing=False, digest=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / 'download'
            status = subprocess.check_output([
                'curl', '-LsS', '--max-time', '1800', '--connect-timeout', '15', '--retry', '2',
                '--proto', '=https', '-o', str(part), '-w', '%{http_code}', url], text=True)
            if status != '200' and not (allow_missing and status == '404'):
                raise ValueError(f'HTTP {status} downloading {url}')
            part.replace(path)
    if digest is not None:
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected file digest for {path.name}')
    return path


def references(raw, genes):
    """Only the initial discovery uses a live UniProt lookup."""
    symbols = ' OR '.join('gene_exact:' + g for g in genes)
    query = f'(organism_id:9606) AND (reviewed:true) AND ({symbols})'
    url = 'https://rest.uniprot.org/uniprotkb/search?' + urlencode(
        dict(query=query, format='tsv', fields='accession,gene_primary,id,length,sequence', size=200))
    result = {}
    with fetch(url, raw / 'proteins.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            gene = row['Gene Names (primary)']
            if genes.get(gene) == row['Entry']:
                protein = row['Sequence']
                assert len(protein) == int(row['Length']) and gene not in result
                result[gene] = hashlib.sha256(protein.encode()).hexdigest()
    if set(result) != set(genes):
        raise ValueError('Missing accession in reviewed human sequences.')
    return result


def translate(seq):
    return ''.join(CODE.get(seq[i:i+3], 'X') for i in range(0, len(seq), 3))


def records(alignment, references):
    """Stream the paired header and sequence lines from UCSC. Human comes first."""
    lookup = {digest: gene for gene, digest in references.items()}
    if len(lookup) != len(references):
        raise ValueError('Nonunique reference sequences.')
    current, selected = None, None
    hits = {}
    with gzip.open(alignment, 'rb') as f:
        for header in f:
            if not header.strip():
                continue
            if not header.startswith(b'>'):
                raise ValueError('Expected an unwrapped FASTA record.')
            name, species = header[1:].split(None, 1)[0].decode().rsplit('_', 1)
            line = next(f).strip()
            if current != name:
                current, selected = name, None
                if species != 'hg38':
                    raise ValueError(f'Expected the human reference first in {name}.')
                if len(line) % 3:
                    continue
                protein = translate(line.decode().upper()).removesuffix('*')
                gene = lookup.get(hashlib.sha256(protein.encode()).hexdigest())
                if gene and (gene not in hits or name < hits[gene][0]):
                    selected = {}
                    hits[gene] = (name, protein, selected)
            if selected is not None:
                if species in selected:
                    raise ValueError(f'Duplicate taxon in {name}.')
                selected[species] = line.decode().upper()
    return hits


def select_sequences(species_names, protein, rows):
    seqs = {}
    for species in species_names:
        seq = rows[species][:3 * len(protein)]
        if len(seq) != 3 * len(protein):
            raise ValueError('Inconsistent sequence length.')
        aa = translate(seq)
        valid = len(aa) - aa.count('X')
        if '*' in aa or valid < .95 * len(aa):
            continue
        matches = sum(a == b and a != 'X' for a, b in zip(aa, protein, strict=True))
        if matches < .75 * valid:
            continue
        seqs[species] = ''.join('---' if a == 'X' else seq[3*i:3*i+3] for i, a in enumerate(aa))
    return seqs


def quality_control(tree, protein, rows):
    mammals, = [node for node in tree.traverse() if len(ete.get_leaf_names(node)) == 62
                and 'hg38' in ete.get_leaf_names(node)]
    seqs = select_sequences(ete.get_leaf_names(mammals), protein, rows)
    assert translate(seqs['hg38']) == protein
    return seqs


def save_alignment(out, tree, seqs):
    clade = ete.get_common_ancestor(tree, list(seqs)).copy()
    clade.prune(list(seqs), preserve_branch_length=True)
    assert sorted(ete.get_leaf_names(clade)) == sorted(seqs)
    assert all(len(n.children) == 2 for n in clade.traverse() if not ete.is_leaf(n))
    clade.dist = 0.
    ete.write_tree(clade, format=1, outfile=str(out / 'tree.nwk'))
    (out / 'alignment.fa').write_text(''.join(f'>{name}\n{seq}\n' for name, seq in seqs.items()))


def candidates(raw, accession, *, xray_only=False):
    path = fetch('https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/' + accession,
                 raw / 'mappings' / (accession + '.json'), allow_missing=True)
    response = json.loads(path.read_text())
    if accession not in response and response.get('message') != 'Requested endpoint does not contain any data':
        raise ValueError(f'Unexpected PDBe mapping result for {accession}.')
    options = set()
    methods = ('x-ray diffraction',) if xray_only else ('x-ray diffraction', 'electron microscopy')
    for row in response.get(accession, []):
        if row['tax_id'] != 9606 or float(row['coverage']) < .8:
            continue
        if row['experimental_method'].lower() not in methods:
            continue
        if not row['resolution'] or float(row['resolution']) > 3.5:
            continue
        options.add((-float(row['coverage']), float(row['resolution']), row['pdb_id'].upper(), row['chain_id']))
    return sorted(options)


@lru_cache(maxsize=1)
def coordinates(path):
    # Several experimental complexes have many copies of the same chain.
    with gzip.open(path, 'rt') as f:
        return MMCIFParser(QUIET=True).get_structure('model', f)[0]


def chain_coordinates(path, chain, protein):
    group = coordinates(path)[chain]
    residues = [r for r in group if (r.id[0] == ' ' or r.resname == 'MSE') and 'CA' in r]
    seq = ''.join(seq1(r.resname, custom_map={'MSE': 'M'}) for r in residues)
    align = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                                  open_gap_score=-5, extend_gap_score=-.2)
    indices = align.align(protein, seq)[0].indices
    i, j = indices[:, (indices >= 0).all(axis=0)]
    matches = sum(protein[a] == seq[b] for a, b in zip(i, j, strict=True))
    if len(i) < .8 * len(protein) or matches < .95 * len(i):
        return None
    return i, np.stack([residues[k]['CA'].coord for k in j]), matches / len(i)


def map_structure(out, raw, accession, protein, locked, *, xray_only=False):
    if locked is not None:
        if locked['status'] == 'no_structure':
            return None
        options = [(0., float(locked['resolution']), locked['pdb'], locked['chain'])]
    else:
        options = candidates(raw, accession, xray_only=xray_only)
    for _, resolution, pdb, chain in options:
        url = f'https://files.rcsb.org/download/{pdb}.cif.gz'
        path = fetch(url, raw / 'models' / f'{pdb}.cif.gz')
        mapping = chain_coordinates(path, chain, protein)
        if mapping is None:
            continue
        i, xyz, identity = mapping
        coords = hashlib.sha256(i.astype('<i4').tobytes() + xyz.astype('<f4').tobytes()).hexdigest()
        if locked is not None and coords != locked['coordinate_sha256']:
            raise ValueError(f'Coordinates have changed for {pdb} {chain}.')
        dist = cdist(xyz, xyz)
        a, b = np.nonzero(np.triu(dist <= 8., 1))
        edges = pd.DataFrame({'site_a': i[a] + 1, 'site_b': i[b] + 1, 'angstrom': dist[a, b]})
        edges.to_csv(out / 'contacts.tsv', sep='\t', index=False, float_format='%.8f')
        np.savez(out / 'coordinates.npz', sites=i, xyz=xyz)
        return dict(pdb=pdb, chain=chain, resolution=resolution, mapped=len(i), identity=identity,
                    contacts=(i[b] - i[a] > 2).sum(), coordinate_sha256=coords)
    return None


def prepare(raw, out, discover):
    out.mkdir()
    genes = pd.read_table(HERE / 'enzymes.tsv').set_index('gene').accession.to_dict()
    if discover:
        locked = {}
        ref = references(raw, genes)
    else:
        manifest = pd.read_table(HERE / 'manifest.tsv', dtype=str, keep_default_na=False).set_index('gene')
        locked = manifest.to_dict('index')
        ref = manifest.protein_sha256.to_dict()
        assert manifest.accession.to_dict() == genes
    tree = ete.PhyloNode(fetch(UCSC + 'hg38.100way.nh', raw / 'hg38.100way.nh', digest=TREE_SHA), format=1)
    source = fetch(UCSC + SOURCE, raw / 'canonical.fa.gz', digest=ALIGNMENT_SHA)
    hits = records(source, ref)
    print(len(hits), 'exact matches', flush=True)
    rows = []
    for gene, acc in genes.items():
        row = dict(gene=gene, accession=acc, protein_sha256=ref[gene], status='no_exact_transcript')
        rows.append(row)
        if gene not in hits:
            continue
        transcript, protein, sequences = hits[gene]
        seqs = quality_control(tree, protein, sequences)
        row.update(transcript=transcript, sites=len(protein), taxa=len(seqs), status='too_few_taxa')
        if len(seqs) < 35:
            continue
        root = out / gene
        root.mkdir()
        placement = map_structure(root, raw, acc, protein, locked.get(gene))
        if placement is None:
            row.update(status='no_structure')
            root.rmdir()
            continue
        row.update(status='included', **placement)
        save_alignment(root, tree, seqs)
        print(gene, transcript, len(seqs), placement['pdb'], placement['chain'], flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'manifest.tsv', sep='\t', index=False, float_format='%.10g', na_rep='NA')
    if not discover and (out / 'manifest.tsv').read_bytes() != (HERE / 'manifest.tsv').read_bytes():
        raise ValueError('Discovery manifest failed to reproduce.')
    print(result.status.value_counts().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--discover', action='store_true')
    args = parser.parse_args()
    prepare(args.raw.resolve(), args.out.resolve(), args.discover)
