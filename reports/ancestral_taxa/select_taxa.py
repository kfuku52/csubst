"""Retain exactly the nonmammalian part of the original UCSC enzyme alignments."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

from Bio import SeqIO
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from sources import ALIGNMENT_SHA, SOURCE, TREE_SHA, UCSC, ete, fetch, quality_control, records
from sources import save_alignment, select_sequences

HERE = Path(__file__).resolve().parent
ENZYMES = HERE.parent / 'ancestral_enzymes'


def choose(raw, source, out, *, replication=False, validation=False):
    if replication and validation:
        raise ValueError('Select one input panel.')
    origin = HERE.parent / 'ancestral_replication' if replication else ENZYMES
    if validation:
        origin = HERE.parent / 'ancestral_structure' / 'validation'
    reference_dir = origin / 'nonmammals' if replication or validation else HERE
    tree = ete.PhyloNode(fetch(UCSC + 'hg38.100way.nh', raw / 'hg38.100way.nh', digest=TREE_SHA), format=1)
    original = pd.read_table(origin / 'manifest.tsv', dtype=str, keep_default_na=False)
    known = original[original.status == 'included'].set_index('gene')
    full = fetch(UCSC + SOURCE, raw / 'canonical.fa.gz', digest=ALIGNMENT_SHA)
    hits = records(full, known.protein_sha256.to_dict())
    assert hits.keys() == set(known.index)
    mammals, = [v for v in tree.traverse() if len(ete.get_leaf_names(v)) == 62 and 'hg38' in ete.get_leaf_names(v)]
    excluded = set(ete.get_leaf_names(mammals))
    eligible = [s for s in ete.get_leaf_names(tree) if s not in excluded]
    assert len(set(eligible)) == len(eligible) == 38
    out.mkdir()
    manifest, taxa = [], []
    for gene, reference in known.iterrows():
        transcript, protein, rows = hits[gene]
        assert transcript == reference.transcript and len(protein) == int(reference.sites)
        old = source / gene
        if replication or validation:
            for path in ['tree.nwk', 'alignment.fa', 'contacts.tsv']:
                if hashlib.sha256((old / path).read_bytes()).hexdigest() != reference[path.split('.')[0] + '_sha256']:
                    raise ValueError(f'Changed {path} for {gene}.')
        expected = {v.id: str(v.seq) for v in SeqIO.parse(old / 'alignment.fa', 'fasta')}
        if quality_control(tree, protein, rows) != expected:
            raise ValueError(f'Original alignment failed to reproduce for {gene}.')
        seqs = select_sequences(eligible, protein, rows)
        if excluded.intersection(seqs):
            raise ValueError('A mammalian taxon passed the exclusion.')
        included = len(seqs) >= 20
        label = 'included' if included else 'too_few_taxa'
        row = dict(gene=gene, transcript=transcript, sites=len(protein), mammalian=len(expected),
                   taxa=len(seqs), status=label, structure=reference.pdb, chain=reference.chain)
        manifest.append(row)
        taxa.append(dict(gene=gene, **{name: int(name in seqs) for name in eligible}))
        print(gene, len(seqs), label, flush=True)
        if not included:
            continue
        root = out / gene
        root.mkdir()
        save_alignment(root, tree, seqs)
        with np.load(old / 'coordinates.npz', allow_pickle=False) as z:
            digest = hashlib.sha256(z['sites'].astype('<i4').tobytes() + z['xyz'].astype('<f4').tobytes())
            assert digest.hexdigest() == reference.coordinate_sha256
        for name in ['coordinates.npz', 'contacts.tsv']:
            shutil.copyfile(old / name, root / name)
        for name in ['tree.nwk', 'alignment.fa', 'contacts.tsv']:
            row[name.split('.')[0] + '_sha256'] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    table = pd.DataFrame(manifest)
    for name, results in [('manifest', table), ('taxa', pd.DataFrame(taxa))]:
        dest = out / (name + '.tsv')
        results.to_csv(dest, sep='\t', index=False, na_rep='NA')
        saved = reference_dir / dest.name
        if saved.exists() and saved.read_bytes() != dest.read_bytes():
            raise ValueError(f'Taxon selection changed in {dest.name}.')
    print(table.status.value_counts().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--replication', action='store_true', help='Select from the 30 additional proteins.')
    group.add_argument('--validation', action='store_true', help='Select from the 35 validation proteins.')
    args = parser.parse_args()
    choose(args.raw, args.source, args.out, replication=args.replication, validation=args.validation)
