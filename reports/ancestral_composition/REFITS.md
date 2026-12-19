# Reconstructing the test pairs from simulated terminal sequences

The [finite background experiment](SAMPLING.md) uses the true ancestral
states and accurate S expectations. Add an end-to-end test with inferred
ancestral states, estimated trees and CSUBST point estimates. Register
the study before generating any new tips. Neither example is in the
coefficient training panel.

## Design

* Use the [PEPC and PGK generators](../ancestral_transfer/PROTOCOL.md).
  Use 24 independent replicates per scaffold, starting at 810001 and
  820001. Generate the flat, rates, contact, random, drift and signal
  arms from every seed. Check the identity of the focal tips in the
  last two arms. Keep the fixed topology, fit ECMK07+F without rate
  classes in IQ-TREE and rerun both the CSUBST empirical_all urn and
  codon references. This stresses a plausible failure mode by leaving
  heterogeneity out of the fitted codon model. It does not estimate
  the error of the empirical +R4 pipeline.
* Train on pairs among the original background tips and score pairs
  among the focal tips, excluding sisters from both. Reconstruct the
  four counts before text formatting. Use exactly the [fixed
  coefficients](weights.tsv) for unseen proteins with site effects
  based on the reconstructed parental amino-acid distributions.
  Compute global decay, VA, VAP and VAS and their [two adaptive
  versions](ADAPTIVE.md). Retain the original unadjusted counts too.
* Within a replicate score the pooled and four bandwise log ωC values
  relative to the generating expectations. Use the inferred parent
  distances for the quartiles and the original distances for a
  sensitivity check. The target for a band is total generating N over
  total background N in that band. The first five backgrounds have
  target one. Only the signal arm contains focal excess. Exclude no
  replicates based on counts or scores. Keep every undefined outcome
  visible. Include changes in predictive N count and allocation log
  score. Report paired simulation intervals with 5,000 draws of entire
  seeds and RNG seed 82341.
* Compare split VAP with global decay, split VA, split VAS and fixed
  VAP. Compare the fixed methods and joint shrinkage alongside them.
  Positive gains denote reductions in absolute log near/far error or
  centered four-band error, or higher predictive scores. Verify that
  all the site methods preserve the global model's pooled estimate
  for the fixed set. Measure whether the inferred shift from drift to
  signal preserves the expected change, given identical focal tips.
  A reduction in a null arm will not be taken as evidence that an
  excess is also retained.

Use a disjoint pilot for round-trip and numerical checks. This
comparison follows two earlier examples with the same input tree
scaffolds. The new replicates give an independent draw of sequences
conditional on each scaffold. The models, references and two structures
are shared with earlier work.
