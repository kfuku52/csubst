# Does contact information transfer to mammalian enzymes?

This panel evaluates the [PEPC and PGK experiment](../ancestral_neighborhood/README.md)
on additional proteins. The [protocol](PROTOCOL.md) and [48 candidate genes](enzymes.tsv)
were recorded before estimating ωC.

## Inputs

The [manifest](manifest.tsv) records all 48 decisions. Two translated human
sequences had no exact match, two alignments retained fewer than 35 taxa,
and seven additional genes had no qualifying structure. The 37 included
genes have 37–61 taxa (median 51), 228–780 codons (median 413) and 47,646
nonlocal contacts in total. Across the selected chains, coordinate coverage
was at least 84.8% and amino-acid identity at mapped positions at least 99.3%.
These are within-chain contacts. Two chains of the same complex need not
have independent evolutionary histories.

The [input script](sources.py) streams the UCSC canonical CDS file without
extracting a genome-wide alignment tree on disk. A reviewed UniProt human
protein identifies its exact translated hg38 transcript. A global alignment
maps experimental Cα positions to that protein. It uses scores +2 for matches,
−1 for mismatches, −5 for opening a gap and −0.2 for extending it. An initial
selection and a second run from the recorded identifiers produced byte-identical
FASTA, tree, contacts and coordinate files for all 37 proteins.

* [UCSC hg38 multiz100way](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/)
  and [knownCanonical.multiz100way.protNuc.fa.gz](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/alignments/)
  supply the reference tree and aligned coding DNA. The script checks both
  SHA-256 digests.
* [UniProtKB](https://www.uniprot.org/uniprotkb/) release 2026_04 supplied
  the reviewed sequences. The manifest records the SHA-256 digest of each
  protein. It contains no raw sequence data.
* [PDBe SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/) best-structures
  mappings identified candidate human structures. Coordinates come from
  [RCSB PDB](https://www.rcsb.org/news/5764422199cccf72e74ca3ee).
  Replay uses fixed PDB identifiers and chain names. Each coordinate
  checksum covers the zero-based mapped positions as little-endian int32
  followed by the corresponding Cα coordinates as little-endian float32.
  All structures and alignments were accessed on 2026-12-19 UTC.

## Reproduce the inputs

Use the CSUBST development environment with Biopython and curl. The run used
CSUBST sources at b058daa, Python 3.12.15, Biopython 1.89, ETE 4.4.0, NumPy
2.5.5, pandas 3.1.2 and SciPy 1.18.1 on macOS arm64. Run from the repository
root. Allow about 0.6 GiB for the download cache. Pass `--discover` to
repeat the selection with live UniProt and PDBe responses in a fresh
directory. Those responses can change over time.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
python reports/ancestral_enzymes/sources.py "$work/raw" "$work/panel"
```

## Fit and validate

Use IQ-TREE 3.1.4 on PATH. The [fitting script](fit.py) uses fixed topology,
ECMK07+F+R4 and a separate seed for each enzyme. The [prediction script](holdouts.py)
processes the 15 combinations of five clade folds. Within each combination it
estimates N site and route rates using branches outside the two held-out
folds. No focal pairs enter the site-conditioned decay fit. The codon
expectations, joint edge posteriors, branch totals and pooled S channel use
the full data. Pair counts use the default product of two edge projections.
Both the observed N counts and the codon and empirical_all N expectations
must match CSUBST searches before any adjustment is evaluated.

```sh
python reports/ancestral_enzymes/check_replay.py "$work/controls"
python reports/ancestral_enzymes/check_scores.py "$work/controls"
python reports/ancestral_enzymes/fit.py "$work/panel" "$work/fits"
python reports/ancestral_enzymes/holdouts.py "$work/fits" "$work/predictions"
python reports/ancestral_enzymes/scores.py "$work/predictions" "$work/summary"
```

The first command repeats the development-gene evaluation from the bundled
IQ-TREE fits. For PEPC and PGK it reproduced 108 earlier summary rows,
including quartiles, near/far ratios and three score changes for all and
terminal pairs. The second command checks how [scores.py](scores.py)
handles zeros, score changes and gene-level resampling. Report any zero
expectation at the precision used for scoring. Keep the unrounded N
projections for both baseline and correction. S is taken from the shared
17-digit CLI table. Zero observed counts contribute zero to a weighted log
term. A positive observed count with a zero mean makes the relevant log
score undefined. Distance bins include all pairs irrespective of counts.

Gene summaries use the [development study's score definitions](../ancestral_neighborhood/README.md).
The paired comparisons give the candidate's gain over the control per
observed N match. For the absolute log ratio, a positive difference
means a smaller magnitude after adjustment. Each gene contributes once.
Percentile intervals use 10,000 draws of whole genes with replacement
(seed 91183), retaining the paired estimates for each gene in every draw.
