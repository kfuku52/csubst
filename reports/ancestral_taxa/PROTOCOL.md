# Transfer to a disjoint set of vertebrate taxa

A [mammalian panel](../ancestral_enzymes/README.md) suggested that using
nearby parental residues can flatten the observed near/far ωC ratio.
The effect was weak relative to whole-sequence divergence and prediction
of the locations of convergent substitutions often worsened. The ordinary
urn showed a small residual gain on the distance contrast from adding
a local term. Reuse the existing alignment columns and human reference
structures, but remove **all mammalian sequences** and refit every model.
Specify the following study before counting qualifying sequences and
estimating effects. This is a replication across taxa, conditional on
the previously selected proteins, columns, alignment procedure and
structures. The families and their constraints are shared.

## Inputs

* Start with the same 37 human enzymes and the exact UCSC transcript
  identifiers and coordinate hashes already recorded. Identify the
  62-tip mammalian clade containing hg38 from the 100-tip reference
  topology. Only its 38-tip complement is eligible. Use the human protein
  to verify the transcript and positions, never as a tip or a source of
  ancestral states in the new fits.
* Apply the original filters for sequence coverage (95%), translated
  identity to human over complete codons (75%), internal stops and
  ambiguous codons separately to each sequence. Require at least 20
  retained nonmammalian tips. This lower count threshold reflects the
  smaller starting set of taxa and still leaves several tips per fold.
  Keep every passing gene. Record all decisions. The identity filter
  can favor especially conserved proteins at greater divergence.
* Prune the original tree and repeat the same fixed-topology
  ECMK07+F+R4 fits with IQ-TREE 3 and both CSUBST searches. Seeds are
  247101 plus the zero-based index in the list of 48 candidates.
  Fit no parameters using a mammalian tip or mammalian ωC value.
  Check underflow warnings and finite counts and include fully masked
  root-adjacent pairs in the diagnostics only.

## Comparisons

Use the original clade partition and held-out calibration procedure.
Report both ordinary count models on sister-excluded pairs, using
unrounded observations and expectations. Contrast contact decay,
whole-sequence decay, their joint fit, degree-matched linear and shuffled
neighbors, bounded agreement and N/S-calibrated increments. Also look
at the same models after excluding branches shorter than 1/L in both
training and evaluation, with L the number of codons. As in the
[precision experiment](../ancestral_enzymes/QUALITY.md), the tree,
endpoint estimates and ordinary count models retain all eligible tips.
Do not filter on the observed number of matching substitutions.

The primary question is whether adding contact divergence to whole
sequence divergence in the ordinary urn again lowers the absolute log
near/far ratio. Test the codon model separately. Record count, allocation,
conditional N/S and four-quartile changes, not just the near/far difference.
Check specificity against sequence and shuffled neighbors with the
[same total slope limits](../ancestral_enzymes/SLOPES.md), and the duplicate
global control. Give genes equal weight, using the same paired bootstrap
as in the mammalian study (10,000 draws with seed 91183).
Compare the effects to the mammalian estimates restricted to exactly
these genes. Use the same gene resamples for the two panels when
comparing effect sizes. The distance quartiles and limits are calculated
within a gene and panel. They need not cover the same distances.

## Transferred site effects

The mammalian [signed experiment](../ancestral_sidechain/SIGNED.md)
found a stronger association with the persistent, site-specific
component of a mirrored spatial contrast than with its changes across
branch pairs. Freeze the predictor and coefficient choices for this
transfer. Use the same 8 Å Gaussian kernel, matched positions and
orientation swaps as previously. Start with each ordinary model's global
decay. Hold the protein's total expected N fixed. Use coefficient −4
for the raw predictor and for the component averaged on training pairs.
Use +1 for the residual after subtracting that average. Use identical
coefficients for each orientation control so that only orientation
changes. The signs and magnitudes were chosen from the mammalian study.
They are not selected on the second set of taxa. The primary comparison
is allocation gain for the training average versus global decay and
the corresponding orientation control. Assess the near/far ratio and
prediction of pair totals separately.

Also try a static weight obtained by taking the background predictor
from the complete mammalian holdout table for the same gene and applying
it to the nonmammalian predictions with the same coefficient −4. The
corresponding orientation control uses the same mammalian table.
This variant transfers site information across taxa explicitly. It is
separate from the methods which use the nonmammalian data alone. This
is an exploratory check for conservation of rate patterns across taxa,
not an estimate of their causal impact.
