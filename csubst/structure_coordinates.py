"""PDB author residue labels shared by site tables, plots and PyMOL."""

import re


def residue_labels(df, chain):
    """Return exact author labels, using positive legacy positions for old tables."""
    label_col = 'pdb_residue_label_' + chain
    if label_col in df:
        return df[label_col].fillna('').astype(str)
    # Parse integer text without passing large identifiers through float.
    values = df['codon_site_pdb_' + chain].astype('string').str.strip()
    digits = values.str.extract(r'^\+?([0-9]+)(?:\.0+)?$', expand=False)
    return digits.fillna('').str.lstrip('0')


def best_chain(df):
    chains = [col.removeprefix('codon_site_pdb_') for col in df if col.startswith('codon_site_pdb_')]
    def score(chain):
        labels = residue_labels(df, chain)
        mapped = labels[labels != '']
        return len(mapped), mapped.nunique(), chain
    return max(chains, key=score, default=None)


def pymol_residue_selection(object_name, chain, labels):
    # A bare minus denotes a PyMOL range. Escape signs and insertion characters
    # before joining exact identifiers with the PyMOL list operator.
    residues = '+'.join(re.escape(label) for label in sorted(set(labels)))
    return '{} and chain {} and resi {}'.format(object_name, chain or '""', residues)
