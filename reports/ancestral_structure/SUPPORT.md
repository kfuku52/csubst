# How much do sparse counts and changes in direction matter?

Two of the eight [nonmammalian replication genes](../ancestral_replication/nonmammals/README.md)
had raw far-band ωC below 0.01. Add a diagnostic to all four panels,
keeping every gene and all original comparisons in their main results.

* Reconstruct the four unrounded counts in each distance quartile from
  the fitted files on the same non-sister clade pairs. Include the
  actual distance limits and the observed pair counts. Verify the
  resulting raw ωC against the per-gene reports.
* Repeat the paired comparisons on genes with all four raw sums at
  least one in each of the four bands. Also check a threshold of five.
  These are sensitivity subsets based on raw data, defined separately
  by baseline and fixed across corrections. Retain undefined values.
  An aggregate of posterior probabilities is not an effective sample
  size. In particular, many pairs can share the same event.
* For each correction record the fraction of defined genes in which
  the signed near/far log ratio reverses sign relative to its control.
  Count cases that both reverse sign and increase the absolute log
  contrast. Include the median and the range of mean gains when
  omitting one gene in turn. This last range is a measure of influence.
  It does not replace a sampling interval.
* Use the contact versus raw, unrestricted global versus raw, direct
  sequence versus global and direct packing versus sequence contrasts.
  Include attenuated direct VA and VAP versus the corresponding fixed
  corrections. Also compare site VAP with site VA. Use the original
  paired gene resampling and four-band error. Empty subsets are retained.
  Interpret results as exploratory throughout.

## Findings

The four panels have 286,624 eligible branch pairs across 92 gene and
taxon combinations, covering 67 distinct gene symbols. Both baselines
use these same pairs. The [736 band records](bands.tsv) reproduce
every unrounded raw profile. In the farthest band of the nonmammalian
replication, the observed N match count summed to just 0.000129
across 262 ASB7 pairs and 0.001184 across 344 EIF2S3 pairs.
These are sums of posterior probabilities.
The corresponding S observations were 36.55 and 68.98. The very low
ωC values are sensitive to sparse N in this band. In the original
nonmammalian enzyme panel RPE had only 0.00000212 observed N matches
in that band.

The table shows reductions in mean absolute log near/far contrast
under the urn from adding P to the [all-position direct VA
model](../ancestral_composition/ALL_SITES.md). Parentheses show the
number of eligible genes. Intervals are paired 95% bootstrap intervals.
There is no bootstrap interval or leave-one-out range with just one
gene. No genes were removed in the first column of comparisons.

| Panel | All | Raw sums ≥1 in every band | Raw sums ≥5 in every band |
| --- | ---: | ---: | ---: |
| Mammalian enzymes | 0.0045 (37) | 0.0026 [−0.0088, 0.0132] (35) | −0.0008 [−0.0128, 0.0104] (30) |
| Other mammalian proteins | 0.0027 (30) | 0.0025 [−0.0090, 0.0139] (26) | 0.0048 [−0.0095, 0.0185] (20) |
| Nonmammalian enzymes | 0.0074 (17) | 0.0074 [−0.0100, 0.0249] (12) | 0.0343 (1) |
| Other nonmammalian proteins | −0.0010 (8) | −0.0004 [−0.0208, 0.0172] (4) | Undefined (0) |

Every estimable interval for the analogous comparison under codon
also included zero. The subsets change gene composition, especially
in nonmammals. The high threshold leaves almost no basis for a claim
about the urn outside mammals.

For the 30 mammalian proteins under the urn, dropping each gene in
turn gave a gain range of 0.00029 to 0.00553 from adding P. The
corresponding range for direct VA over all-position global decay was
0.0284 to 0.0377. Global decay reversed the raw contrast in five genes,
making the absolute contrast worse in two. Adding direct VA to global
reversed it in three and worsened it in one of those three. Adding
P to direct VA reversed it in one and improved that gene. Under codon
global decay produced six reversals including two worse outcomes, and
neither direct comparison produced a reversal.

The [sensitivity table](support.tsv) reports reversal and overshoot
counts relative to the indicated control in the near/far rows only.
Divide by `valid` for the corresponding fraction. The two fields are
undefined for four-band RMS.

## Reproduction

Use the [same four panels and environment](../ancestral_composition/SHRINKAGE.md#reproduction)
with CSUBST 1.19.14 at b058daa and Python 3.12.15 on macOS arm64.
From the repository root run the following commands. The first
consolidates the [matched profiles](profiles.tsv) and [paired
estimates](effects.tsv) from the archived studies and puts their scores
on the same raw reference scale. The next four recompute the unrounded
counts. The last checks the reference tables, distance ties, quartile
assignment and complete count sums.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/overview.py" "$work/overview"
python "$d/bands.py" enzymes "$work/fits" "$work/bands-enzymes"
python "$d/bands.py" taxa "$work/other-fits" "$work/bands-taxa"
python "$d/bands.py" replication "$work/replica-fits" "$work/bands-replication"
python "$d/bands.py" outside "$work/outside-fits" "$work/bands-outside"
python "$d/support.py" "$work" "$work/overview/profiles.tsv" "$work/support"
```
