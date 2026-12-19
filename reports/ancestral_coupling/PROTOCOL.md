# Can a shared destination component improve structural correction?

The earlier approach estimates a decay in matching counts without modeling
how much additional agreement is compatible with the two destination
profiles. Here the nonnegative excess has an explicit upper bound. Learn
its size on background branches and apply it to focal pairs without using
their observed matching counts. Record this plan before evaluating the
new estimator. Keep it separate from the existing CLI and its reference
expectations.

## Estimator

For an eligible site and a pair of branches let u and v be the nonnegative
vectors of expected N mass by destination amino acid, and U and V their
sums. Use the existing projected N-only urn expectations with the shared
second moment m, or the projected codon model with m = 1. Define

    B = m sum_k u_k v_k
    H = m sum_k min(u_k V, v_k U)
    E = B + λ A (H − B)

When U and V are positive, H / (m U V) is the maximum equality probability
among couplings of the two normalized destination distributions. The
common part has mass sum of their componentwise minima. Both profiles
retain their original marginal distribution after mixing with the independent
coupling. When either sum vanishes, B and H are zero. The urn projections
are inclusion intensities and their sum need not be an event probability.
The bound concerns the conditional destination distribution given two
events. It does not put a probability interpretation on every urn total.

A is the average over 8 Å Cα contacts (alignment separation >2) of
one minus total variation between the two parental amino-acid posteriors.
This measures distributional overlap. It is an upper bound on the equality
probability, including when both posteriors are uncertain. Compare against
no correction, constant agreement, linear and random neighbors, and
whole-sequence agreement with the focal site omitted. Give all maps the
same support. Set A to zero without support. Consider a shared-state
latent quantile only as a simulation control. Its agreement need not be
maximal.

Sum over background pairs and sites, and let Y and Z denote the observed
N and S totals and T the expected S total. Choose

    λ = clip((Y T / Z − sum B) / sum[A (H − B)], 0, 1)

Return zero for an uninformative S channel or no available excess, and
record the fallback. For positive excess in range the background pooled
ωC is one by construction. This is a strong assumption. A global
intercept-only control uses the same background target. The constant A
control tests the effect of allowing extra agreement without any structural
variation. Each pair and its S expectation remain in the comparison.
The primary test is whether the contact model beats both the constant
and the whole-sequence alternatives, with no selection by flattening.

## Validation

1. Check the algebra with explicit small couplings, zeros, permutations
   of amino-acid order, held-out perturbations and both clipping boundaries.
   Verify that summing B reproduces the same baseline as in the earlier fits.
2. Use the [paired simulator](../ancestral_transfer/PROTOCOL.md) with known
   parents and generating rates. Integrate the expected observations over
   terminal outcomes and over random drivers conditional on those parents.
   Compare site and pair count scores to the exact shared-quantile ceiling.
   Use seeds 410001–410064 for PEPC and 420001–420064 for PGK. This test
   measures the information available under a favorable data-generating
   process without reconstruction noise.
3. For reconstructed observations refit an independent panel with the
   four-category ECMK07+F+R4 model. Use complete seed blocks containing
   variable N rates, contact, random driver, drift, focal signal and contact
   plus focal signal. Use new seed ranges starting at 310001 and 320001.
   Select the number of replicates from pilot runtimes before inspecting
   the fitted effect. Use the same errors, paired recovery and uncertainty
   measures as in the [single-rate study](../ancestral_transfer/README.md).
4. Compare models on the [37 enzymes](../ancestral_enzymes/PROTOCOL.md)
   and report PEPC and PGK separately. Use the same clade holdouts, paired
   gene-level uncertainty and prespecified gains in predicting N counts,
   allocation among sites and N/S odds. For the N-only urn also examine
   whether calibration is sensitive to training the same site and route
   rates on the branches used for background counts. These experiments
   can distinguish predictive performance from stabilization of the log
   distance contrast. They cannot establish the biological truth on a
   real protein or validate a test of significance.

### Four-category panel size

At 226 s for the first PEPC pilot refit, plan 32 complete seed blocks
per protein for the four-category comparison (310001–310032 and
320001–320032), with six arms per seed, totaling 384 independent refits.
Use the same seeds for all estimators within a block. The pilot streams
93601 and 103601 are excluded. Retain the generating-distance sensitivity
analysis and report the effective number of complete blocks in all cases.

### Exploratory check for changes of scale between holdouts

The development genes showed that a different constant multiplier in each
holdout can move the pooled near/far ratio. Evaluate two diagnostics before
inspecting the 37-gene outcomes. First, profile separate fold intercepts in
the two distance bins. Second, multiply each fitted N expectation by the
ratio of the original to the adjusted sum on that fold's scored pairs.
This uses scored expectations and no scored pair-match responses. It fixes
the pooled level of ωC on the prespecified set, and collapses an intercept-only
adjustment back to the baseline. It cannot fix error in the pooled level.
Report these alongside the prespecified unnormalized results.
