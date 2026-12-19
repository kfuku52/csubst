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

## Fit checks and paired sensitivity

All 37 fits used the specified model, data sizes and seeds. Of 161,241
branch pairs, 3,657 involved a root child. These were exactly the rows
with undefined expectations under [CSUBST's mask](../../csubst/omega.py).
They do not enter the holdouts. There were 190 near-zero internal branches
in 35 trees. [Fit diagnostics](quality.tsv) cover all 37 alignments.

FBP1 and SUCLG1 accounted for all 111 numerical underflow warnings,
each **after** IQ-TREE's best score line. In FBP1 all 19,604 marginal
probability rows contained non-finite entries. In SUCLG1 all 18,338
did. The external site-rate tables were finite. The [safe
refits](safe.tsv) did not resolve the marginal table issue. They gave the
same documented likelihood and total branch length, and identical
pair keys, distances and all six counts (observed N/S, both pairs of
expected N/S) at output precision.

The joint-endpoint calculations use the tip observations, tree and model.
The [rate mixture reader](../../csubst/endpoint_io.py) uses the category
rates and probabilities reported in the IQ-TREE report. Both
[perturbation checks](check_marginals.py) reproduced every value in both
CLI search tables for 6,167 FBP1 and 5,000 SUCLG1 pairs. The four arrays
of observed matches, predicted codon profiles, parental amino-acid
distributions and N totals were unchanged. The regenerated PGK case had
31 warnings after the best score and 12,927 non-finite rows. Both
perturbations left all 1,714 pairs in both searches and 100 projected
arrays unchanged after verifying the stored record. These checks concern
only the joint calculations in this study. They do not validate the
affected files for marginal inference or establish how often such
warnings occurred among the temporary simulation fits.

[Exclusion checks](warnings.tsv) repeat the paired contrasts on the full
panel, on the 35 remaining after removing FBP1 and SUCLG1, and on 33
genes after also removing ALDOA and MDH2 (rare codons). The mean
incremental count score for contact decay beyond whole-sequence divergence
in the N-only urn was +0.00033, +0.00039 and +0.00042 per match, each
with intervals spanning zero. In the sister-excluded empirical_all urn
the decreases in absolute near/far log ratio were +0.0171, +0.0171 and
+0.0164, respectively. With the codon model they were +0.0088, +0.0106
and +0.0095. Only the middle codon interval excluded zero. This
sensitivity of interval endpoints argues against a binary interpretation.

## Reproduce the diagnostics

Use the [enzyme environment](README.md#fit-and-validate) and the
[standard comparisons](STANDARD.md) with `--profile-odds`. The PGK
perturbations additionally need the [four-category
panel](../ancestral_coupling/README.md). The last check reuses the other
37 completed fits. All original input files are preserved.

```sh
d=reports/ancestral_enzymes
python "$d/fit_quality.py" "$work/fits" "$work/quality" --safe-refit "$work/panel"
python "$d/check_marginals.py" "$work/fits" --gene SUCLG1
python "$d/check_marginals.py" "$work/fits" --gene FBP1 --panel "$work/four-rates"
python "$d/quality_effects.py" "$work/quality/quality.tsv" "$work/summary" \
  "$work/standard-odds" "$work/quality/warnings.tsv"
```
