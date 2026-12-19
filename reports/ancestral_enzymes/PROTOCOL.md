# Test the ancestral contact effect on additional proteins

The PEPC and PGK comparison favored whole-sequence divergence over divergence
in 3D neighborhoods for predicting N matches. The present panel tests whether
this transfers to other proteins. Freeze the panel, filters and main contrasts
before calculating ωC. Keep all conforming genes irrespective of the fitted
distance trend or the abundance of convergence.

## Sampling

* Use [these 48 human metabolic enzymes](enzymes.tsv). This is a purposive
  convenience sample. It excludes the two proteins used in development.
* Take the [UCSC hg38 100-way canonical nucleotide alignments](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/alignments/)
  and [tree](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/).
  Match the translated hg38 sequence exactly to the reviewed human UniProt
  sequence, dropping a terminal stop. Break ties by transcript identifier.
  Keep the 62-member mammalian clade. Mask incomplete or ambiguous codons.
  Exclude a sequence if it has an internal stop, under 95% codon coverage
  or under 75% amino-acid identity to human over complete codons. Require
  at least 35 taxa including human. Use the induced tree with branch lengths
  refitted by IQ-TREE 3 under ECMK07+F+R4 on each alignment.
* Use the [PDBe SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/) best-structures
  resource. Consider human X-ray or electron microscopy structures with
  reported resolution at most 3.5 Å and at least 80% coverage. Prefer
  higher coverage, then higher resolution, then PDB and chain code.
  Analyze the first chain in this order that aligns with at least 80%
  coordinate coverage and at least 95% identity over mapped residues.
  Use within-chain Cα contacts at 8 Å with alignment separation above two.
  Do not impute missing coordinates.
* Record exclusions, fitted diagnostics and sequence/structure identifiers.
  Use a fixed reference structure per protein. Chromosome alignments and a
  common species topology do not establish gene-tree concordance or orthology.

## Comparisons

Replicate the [clade holdout design](../ancestral_neighborhood/README.md).
Estimate N site and route rates outside both scored folds, using the
N-only urn. Hold branch totals, S expectations and inferred ancestors
fixed in matched comparisons. Include a codon baseline and check the
N posterior second moment separately. No pair outcome threshold. Zero
expectations need explicit reporting. Leave the CSUBST CLI unchanged.

The primary question is whether spatial divergence improves the held-out
prediction of N match counts beyond whole-sequence divergence. Compare the
joint fit with whole-sequence alone. Also compare contact, linear-neighbor,
random-neighbor, global and tree predictors separately against no adjustment,
with support matched within an alignment. Use the per-observed-N change
in Poisson log score, including the change in the expected total. Show
changes in the allocation of N matches among sites and in conditional N/S
odds. Assess distance dependence via the absolute near/far log ratio of
pooled ωC, based on parent-distance quartiles without splitting ties.
Repeat in terminal pairs only. A flatter trend is a descriptive outcome.
There are no biological truth labels for this panel.

Give each gene equal weight. Report means, medians, sign counts, and
percentile intervals by resampling genes as units, with a paired draw
for all methods. Genes share species and may share evolutionary history,
so uncertainty describes variability within the panel. Also show the
observation-weighted contrast to evaluate the effect of large genes.
Any changes to the estimator informed by this panel require independent
checks before prospective use.
