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

## Does the 3D neighborhood add information?

**There is a smaller near/far difference on average. Its reduction does
not appear specific to the contact map.** The 37 genes yielded 144,039
held-out pairs, including 46,414 pairs of terminal edges. All 37 genes
had estimable near and far ωC. The unadjusted near/far ratio exceeded
one for 32 genes under the N-only urn and 30 under the codon model.
The geometric mean ratios were 1.445 and 1.356. These are descriptive
trends across proteins without known ground truth.

The table gives the gene mean of |log(ωC near / ωC far)|, using parent
distance quartiles. Smaller values indicate less variation between the two
extreme quartiles. Ordinary all-branch urn results with the usual sister
filter are a [separate comparison](STANDARD.md).

| Estimator | Unadjusted | Contacts | Whole sequence | Whole sequence + contacts |
| --- | ---: | ---: | ---: | ---: |
| N-only urn | 0.4265 | 0.3989 | 0.3352 | 0.3293 |
| Codon | 0.3798 | 0.3622 | 0.3004 | 0.2919 |

* For the primary comparison, adding contacts to whole-sequence
  divergence in the N-only urn changed the held-out count score by
  +0.00033 [−0.00250, +0.00288] per N match. The median was effectively
  zero and the observation-weighted gain was +0.00027. With terminal
  edges alone the mean gain was −0.00138 [−0.00514, +0.00194].
* The extra decrease in absolute log ratio was +0.00596
  [−0.00862, +0.01733]. Prediction of **which sites** accumulated
  matches worsened by 0.00343 [0.00108, 0.00595] log units per match.
  The codon and N second-moment models showed similar patterns.
* Relative to no adjustment, contacts reduced the absolute log ratio
  in 31/37 genes with the N-only urn and 29/37 with the codon model.
  The reductions relative to shuffled neighbors were −0.00214
  [−0.01344, +0.00811] and −0.00003 [−0.01063, +0.01100]. Linear
  sequence neighbors also performed similarly to contacts. The
  whole-sequence predictor gave a larger average reduction without
  using the local arrangement of residues.
* Three genes contributed positive observed S matches with zero urn S
  expectation at CLI precision. The conditional N/S comparisons for the
  N-based methods use 34 genes for all pairs and 36 for terminals.
  Count, allocation and distance contrasts use all 37. See the
  [numerical checks](QUALITY.md) for the affected rows and fits.

![Paired changes in prediction score and distance trend](paired_effects.png)

The points compare matched pairs within each protein. The lower left
quadrant indicates worse predictions and a larger near/far contrast.
Counts of positive changes use strict signs, including changes close to
machine precision. See the [point values](paired_effects.tsv), [per-gene
estimates](genes.tsv) and [paired effects](contrasts.tsv) for all controls,
sign counts, contributing genes, mean, median and observation-weighted
values. To recreate the figure and its point table run the following
after the fits and predictions above.

```sh
python reports/ancestral_enzymes/plot_effects.py "$work/predictions" "$work/scatter"
```

Resampling genes preserves the dependence among branch pairs within
each protein. Shared taxa, similar functions and possible gene-family
relationships still limit independence among proteins. Intervals
summarize this panel. No correction for the multiple secondary
comparisons or prospective claim of improved biological accuracy is made.
