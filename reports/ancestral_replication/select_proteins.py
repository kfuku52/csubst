"""Select a fixed low-redundancy sample separately from the original enzyme genes."""
import argparse
import hashlib
from pathlib import Path
import sys
from urllib.parse import urlencode

import pandas as pd
from Bio import Align

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from sources import (ALIGNMENT_SHA, SOURCE, TREE_SHA, UCSC, ete, fetch, map_structure, quality_control,
                     records, references, save_alignment)

HERE = Path(__file__).resolve().parent
ENZYMES = HERE.parent / 'ancestral_enzymes'
QUERY = '(organism_id:9606) AND (reviewed:true) AND (length:[200 TO 500]) AND (database:pdb)'
FIELDS = 'accession,gene_primary,id,length,xref_pdb,sequence'
COUNT = 96
VALIDATION = HERE.parent / 'ancestral_structure' / 'validation'
CONFIRMATION = VALIDATION.parent / 'confirmation'
FINAL_COUNT = 48
UNIPROT_SHA = '2ef65f603177871c094729187024ea45cb03a1fffc6ee16c739aa1c3f40ce3ab'


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def proteins(cache, raw):
    old = pd.read_table(ENZYMES / 'manifest.tsv', dtype=str, keep_default_na=False).set_index('gene')
    hashes = references(cache, old.accession.to_dict())
    if hashes != old.protein_sha256.to_dict():
        raise ValueError('Unexpected original proteins.')
    aa = pd.read_table(cache / 'proteins.tsv', dtype=str).set_index('Entry')
    originals = {gene: aa.at[row.accession, 'Sequence'] for gene, row in old.iterrows()}
    url = 'https://rest.uniprot.org/uniprotkb/stream?' + urlencode(dict(query=QUERY, format='tsv', fields=FIELDS))
    path = fetch(url, raw / 'uniprot.tsv')
    df = pd.read_table(path, dtype=str, keep_default_na=False).rename(columns={
        'Gene Names (primary)': 'gene', 'Entry': 'accession', 'Sequence': 'protein'})
    if not df.accession.is_unique or df.empty or not df.accession.str.fullmatch('[A-Z0-9]+').all():
        raise ValueError('Invalid accession list.')
    if not (df.protein.str.len() == df.Length.astype(int)).all() or not df.protein.str.len().between(200, 500).all():
        raise ValueError('Inconsistent lengths.')
    mask = (df.gene.str.fullmatch('[a-zA-Z0-9-]+') & ~df.gene.duplicated(keep=False)
            & ~df.gene.isin([*old.index, 'PGK1', 'PGK2']) & ~df.accession.isin(old.accession)
            & df.protein.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+') & ~df.protein.duplicated(keep=False)
            & (df.PDB != ''))
    items = df.loc[mask, ['gene', 'accession', 'protein']].copy()
    items['order'] = items.accession.map(lambda s: digest('csubst-structure-1/' + s))
    items['protein_sha256'] = items.protein.map(digest)
    if items.gene.str.casefold().duplicated().any():
        raise ValueError('Reference labels collide on a case-insensitive filesystem.')
    print(len(df), 'UniProt rows,', len(items), 'eligible before sequence screening.', flush=True)
    print('UniProt TSV SHA256', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    return originals, items.sort_values('order')


def identity(aligner, a, b):
    alignment = aligner.align(a, b)[0]
    return alignment.counts().identities / min(len(a), len(b))


def screen(items, hits, original, tree, *, count=COUNT):
    previous = original.copy()
    aligner = Align.PairwiseAligner(mode='global', match_score=2., mismatch_score=-1.,
                                    open_gap_score=-5., extend_gap_score=-.2)
    remaining = count
    rows = []
    for item in items.itertuples():
        gene = item.gene
        row = dict(gene=gene, accession=item.accession, protein_sha256=item.protein_sha256,
                   status='no_exact_transcript')
        rows.append(row)
        if gene not in hits:
            continue
        transcript, protein, source = hits[gene]
        seqs = quality_control(tree, protein, source)
        row.update(transcript=transcript, sites=len(protein), taxa=len(seqs), status='too_few_taxa')
        if len(seqs) < 35:
            continue
        score, nearest = max((identity(aligner, protein, p), key) for key, p in previous.items())
        row.update(closest=nearest, maximum_identity=score, status='redundant')
        if score >= .4:
            continue
        previous[gene] = protein
        row.update(status='candidate')
        remaining -= 1
        if not remaining:
            return pd.DataFrame(rows)
    raise ValueError('Insufficient eligible sequences.')


def continuation(current, previous=(HERE,)):
    """Keep all earlier candidates in the identity screen, then verify and remove the prefix."""
    offset = 0
    for folder in previous:
        prefix = (folder / 'screen.tsv').read_bytes()
        n = len(prefix.splitlines()) - 1
        text = current.iloc[offset:offset+n].to_csv(sep='\t', index=False, float_format='%.10g', na_rep='NA')
        if text.encode() != prefix:
            raise ValueError('Earlier screen did not reproduce.')
        offset += n
    return current.iloc[offset:].copy()


def design(next_sample=False, confirmation=False):
    if next_sample and confirmation:
        raise ValueError('Select one sample.')
    if confirmation:
        return CONFIRMATION, FINAL_COUNT, (HERE, VALIDATION)
    return (VALIDATION, COUNT, (HERE,)) if next_sample else (HERE, COUNT, ())


def sample_options(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--next-sample', action='store_true', help='Use candidates 97–192 from the same screen.')
    choice.add_argument('--confirmation', action='store_true', help='Use the reserved candidates 193–240.')


def prepare(cache, raw, out, discover, *, next_sample=False, confirmation=False):
    registry, count, previous = design(next_sample, confirmation)
    out.mkdir()
    tree = ete.PhyloNode(fetch(UCSC + 'hg38.100way.nh', cache / 'hg38.100way.nh', digest=TREE_SHA), format=1)
    fasta = fetch(UCSC + SOURCE, cache / 'canonical.fa.gz', digest=ALIGNMENT_SHA)
    if discover:
        original, items = proteins(cache, raw)
        if previous and hashlib.sha256((raw / 'uniprot.tsv').read_bytes()).hexdigest() != UNIPROT_SHA:
            raise ValueError('The extended screen requires the same source release.')
        hits = records(fasta, items.set_index('gene').protein_sha256.to_dict())
        print(len(hits), 'exact transcript matches.', flush=True)
        selected = screen(items, hits, original, tree, count=len(previous) * COUNT + count)
        selected = continuation(selected, previous)
        selected.to_csv(out / 'screen.tsv', sep='\t', index=False, float_format='%.10g', na_rep='NA')
        panel = selected[selected.status == 'candidate']
        locked = {}
    else:
        panel = pd.read_table(registry / 'manifest.tsv', dtype=str, keep_default_na=False)
        locked = panel.set_index('gene').to_dict('index')
        hits = records(fasta, panel.set_index('gene').protein_sha256.to_dict())
    if len(panel) != count or not panel.gene.is_unique or not panel.gene.str.fullmatch('[a-zA-Z0-9-]+').all():
        raise ValueError('Invalid candidate set.')
    rows = []
    for i, item in enumerate(panel.itertuples(), 1):
        gene = item.gene
        transcript, protein, source = hits[gene]
        seqs = quality_control(tree, protein, source)
        if transcript != item.transcript or len(seqs) != int(item.taxa) or len(protein) != int(item.sites):
            raise ValueError(f'Inconsistent transcript for {gene}.')
        folder = out / gene
        folder.mkdir()
        mapping = map_structure(folder, raw, item.accession, protein, locked.get(gene), xray_only=True)
        row = dict(gene=gene, accession=item.accession, protein_sha256=item.protein_sha256,
                   transcript=transcript, sites=len(protein), taxa=len(seqs), status='no_structure')
        if mapping is None:
            folder.rmdir()
        else:
            row.update(status='included', **mapping)
            save_alignment(folder, tree, seqs)
            for name in ['tree.nwk', 'alignment.fa', 'contacts.tsv']:
                row[name.split('.')[0] + '_sha256'] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        rows.append(row)
        print(i, gene, row['status'], row.get('pdb', '-'), flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'manifest.tsv', sep='\t', index=False, float_format='%.10g', na_rep='NA')
    if not discover and (out / 'manifest.tsv').read_bytes() != (registry / 'manifest.tsv').read_bytes():
        raise ValueError('Panel failed to reproduce.')
    print(result.status.value_counts().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path, help='Original UCSC and enzyme cache')
    parser.add_argument('raw', type=Path, help='Cache for the additional references')
    parser.add_argument('out', type=Path)
    parser.add_argument('--discover', action='store_true', help='Discover new identifiers in place of locked inputs')
    sample_options(parser)
    args = parser.parse_args()
    prepare(args.cache.resolve(), args.raw.resolve(), args.out.resolve(), args.discover,
            next_sample=args.next_sample, confirmation=args.confirmation)
