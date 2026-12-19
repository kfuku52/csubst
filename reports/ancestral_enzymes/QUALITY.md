# Which estimates depend on numerical details of the fits?

Use three separate checks on the [37 mammalian enzyme alignments](README.md).
These are sensitivity analyses prompted by diagnostics during the primary
analysis. Preserve all original analyses and all original genes.

## Fitted trees and external probabilities

Check the membership, input dimensions, seed, model, maximized likelihood,
four fitted rates and probabilities, and both search manifests. Recompute
the mask for expectations involving a root child on the original topology.
The CSUBST pair tables deliberately omit those expectations. Count
near-zero internal branch warnings in the IQ-TREE reports and log the
number of rare state and numerical underflow warnings. Locate the latter
relative to the best reported score and count non-finite marginal
probability rows and their sites.

For FBP1 and SUCLG1, which had non-finite rows, use two negative controls
on **copies** of the fits. Replace every external marginal distribution
with a point mass, or reverse the external site-specific rate summaries
while retaining their site labels. Repeat both CLI searches and project
states and counts. Separately repeat the original fits with IQ-TREE's
`--safe` kernel, retaining the seed and topology. Compare each set of counts
to the original at the CLI output precision. Also summarize the primary
and standard contrasts excluding the affected genes, then excluding all
genes with a rare codon or underflow warning. When checking simulated
data, regenerate PGK +R4 contact_signal seed 320029 with the same model,
check projected arrays against the stored record, and repeat both
perturbations. Simulated fits do not retain all intermediate files.

## Zeros and branch lengths

In the primary N-only analysis, GLUL, IDH1 and RPE each had one positive
S observation with zero empirical S expectation in the fixed-precision
table. Their log scores for conditional N/S odds are undefined under the
planned calculation. Retain that result. Separately recalculate the pooled
urn expectations and observed matches from the endpoint projections
before formatting. Compare with the recorded searches and repeat the
conditional score with unrounded values. Do not add pseudocounts or
ignore positive observations.

The IQ-TREE reports identified near-zero internal branches in 35 of the
37 trees. For a supplemental comparison on the ordinary count models,
repeat the standard sister-excluded clade holdouts after requiring **each**
edge in each training or test pair to have fitted length at least 1/L,
where L is the number of codons. This corresponds to one expected
substitution over the alignment under the unit-rate assumption. Use the
unrounded counts and hold the original fitted trees, site models, fold
labels and other settings fixed. Apply the same length rule to both
terminal and internal edges. Recompute distance quartiles on the retained
pairs and compare with the same unrounded analysis on all non-sister
pairs. Examine contact versus no adjustment, whole sequence versus no
adjustment and incremental contact effects for decay and bounded fits,
including the N/S-calibrated variants. Reuse the paired 10,000 gene draws
of the [standard experiment](STANDARD.md). This filter checks dependence
on very short scored edges. It leaves the short edges and their uncertainty
in the ancestral reconstructions and underlying count models.
