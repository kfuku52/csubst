"""Fill repeated ambiguous and missing codons in an alignment tip."""

import numpy as np


def fill_unresolved(seq, state_matrix, sites, state_indices):
    if not sites.size:
        return
    if seq.isascii():
        codons = np.frombuffer(seq.encode("ascii"), dtype="S3")[sites]
    else:
        codons = np.array([seq[3 * site:3 * site + 3] for site in sites])
    distinct, groups = np.unique(codons, return_inverse=True)
    for group, codon in enumerate(distinct):
        codon = codon.decode("ascii") if isinstance(codon, bytes) else str(codon)
        indices = state_indices(codon)
        if indices:
            state_matrix[np.ix_(sites[groups == group], indices)] = 1 / len(indices)
