"""Check identifiers, tree pruning, eligibility and structural carryover without using the selector."""
import argparse
import hashlib
from pathlib import Path

from Bio import Phylo, SeqIO
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def tips(path):
    sequences = list(SeqIO.parse(path / 'alignment.fa', 'fasta'))
    entries = {s.id: str(s.seq.translate(gap='-')) for s in sequences}
    tree = Phylo.read(path / 'tree.nwk', 'newick')
    assert len(sequences) == len(entries)
    assert sorted(t.name for t in tree.get_terminals()) == sorted(entries)
    return entries


def check(tree, parent, selected, *, validation=False):
    original = Phylo.read(tree, 'newick')
    whole = {n.name for n in original.get_terminals()}
    clades = [{n.name for n in c.get_terminals()} for c in original.get_nonterminals()]
    mammals, = [c for c in clades if 'hg38' in c and len(c) == 62]
    registry = HERE.parents[1] / 'ancestral_structure' / 'validation' if validation else HERE.parent
    old = pd.read_table(registry / 'manifest.tsv').set_index('gene')
    accepted = old[old.status == 'included']
    study = pd.read_table(registry / 'nonmammals/manifest.tsv').set_index('gene')
    taxa = pd.read_table(registry / 'nonmammals/taxa.tsv').set_index('gene')
    assert set(taxa.columns) == whole - mammals and len(taxa.columns) == 38
    assert accepted.index.equals(study.index) and accepted.index.equals(taxa.index)
    assert (taxa.sum(axis=1) == study.taxa).all()
    assert study.status.eq('included').equals(study.taxa >= 20)
    assert (taxa.isin([0, 1])).all().all()
    assert accepted.transcript.equals(study.transcript)
    training = pd.read_table(HERE.parents[1] / 'ancestral_enzymes/manifest.tsv')
    assert not set(training.gene) & set(study.index)
    assert not set(training.protein_sha256) & set(accepted.protein_sha256)
    checked = set()
    for gene, row in study.iterrows():
        old_path, path = parent / gene, selected / gene
        source = tips(old_path)
        assert set(source) <= mammals and len(source) == row.mammalian
        if row.status != 'included':
            assert not path.exists()
            continue
        human = source['hg38']
        assert len(human) == row.sites
        assert hashlib.sha256(human.encode()).hexdigest() == accepted.loc[gene, 'protein_sha256']
        observed = tips(path)
        assert set(observed) == set(taxa.columns[taxa.loc[gene].eq(1)])
        assert 'hg38' not in observed and not mammals.intersection(observed)
        checked.update(observed)
        for seq in observed.values():
            assert len(seq) == len(human) and '*' not in seq and 'X' not in seq
            nonempty = len(seq.replace('-', ''))
            assert nonempty >= .95 * len(seq)
            assert sum(a == b for a, b in zip(seq, human, strict=True)) >= .75 * nonempty
        for filename in ['coordinates.npz', 'contacts.tsv']:
            assert (path / filename).read_bytes() == (old_path / filename).read_bytes()
        with np.load(path / 'coordinates.npz', allow_pickle=False) as item:
            raw = item['sites'].astype('<i4').tobytes() + item['xyz'].astype('<f4').tobytes()
            assert hashlib.sha256(raw).hexdigest() == accepted.loc[gene, 'coordinate_sha256']
    print(study.status.eq('included').sum(), 'genes and', len(checked), 'distinct nonmammalian species verified.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ['tree', 'parent', 'selected']:
        cli.add_argument(key, type=Path)
    cli.add_argument('--validation', action='store_true', help='Verify the 35-protein validation selection.')
    args = cli.parse_args()
    check(args.tree, args.parent, args.selected, validation=args.validation)
