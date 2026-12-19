# Can a background calibration preserve a genuine distance signal?

Planned before inspecting the new panel. The [real-data experiment](../ancestral_neighborhood/README.md)
identified a confounder. An adjustment for differences between ancestral
sequences can improve predictions while absorbing genuine distance-dependent
convergence. Here the reference is the expected number of matches under
the process shared with **non-focal branches**.

## Paired experiment

Use the PEPC and PGK tree scaffolds from CSUBST. Keep the internal tree
and set eligible terminal lengths to 0.08. Preselect 24 of 70 PEPC and
12 of 33 PGK eligible tips at evenly spaced positions in the input leaf
order. Train decay coefficients only on pairs among the remaining tips.
Use each focal pair once. Include sister pairs. Retain all four count
sums. No cutoff on an estimated outcome. Reconstruct ancestors jointly on
all tips with fixed topology, independently refitting each alignment.

Internal sites evolve independently at equilibrium under the bundled
ECMK07 generator. The static rate mixture has four equally ranked classes
with multipliers 0.1, 0.4, 1, 2.5. Rank by increasing accessible surface
area for PEPC and decreasing weighted contact number for PGK. Unmapped
sites use 1. By default only off-diagonal N entries change, with the
diagonal restored. Use the original generator in the flat case and scale
all of Q in the common-rate case.

On terminal edges, first sample ordinary endpoints. On selected sites,
resample the destination conditional on an N event, preserving the
per-branch marginal transition distribution. A shared uniform quantile
couples destinations in amino-acid order. A spatial background shares
a quantile when the parents agree at a uniformly chosen nonlocal contact
of the focal site. Use the existing 8 Å map with alignment separation >2.
Leave sites without such contacts independent. A random control instead
chooses a nonlocal mapped residue independently of 3D distance, retaining
the set of eligible focal sites. A drift background uses independent
latent uniforms inherited down internal edges with replacement at rate
4 per branch-length unit. A pair shares this quantile with probability
exp(−4d) for parent distance d. The coupling probability is 0.2 in each
arm, with disjoint masks when two arms are present.

| Scenario | Background on all tips | Excess on focal tips only |
| --- | --- | --- |
| flat | Constant rates | None |
| rates | N rate classes | None |
| common | Shared N and S rate classes | None |
| contact | N rate classes and spatial coupling | None |
| random | N rate classes and random-neighbor coupling | None |
| drift | N rate classes and drift | None |
| signal | N rate classes | Drift |
| contact_signal | N rate classes and spatial coupling | Drift |
| contact_uniform | N rate classes and spatial coupling | Common uniform |

The focal tip sequences under drift and signal must be **identical**
within a seed. The two scenarios require different interpretations
because of what happens outside the focal tips. Drift is a background in
one case and a true excess in the other. The simulator will verify the
identity explicitly. This comparison tests the value of independent
background branches and the cost of reusing focal responses.

## Targets and evaluation

Compute generating means by integrating the parental codon pair over
the stationary joint distribution given the true parent distance. For
coupled N events use the intersection lengths of the two categorical
quantile intervals. Contact and random-driver equality probabilities
are averaged over the possible driver positions. Independence of distinct
sites on internal edges makes this integration exact. No N or S branch
totals change under the coupling. S means are identical with and without
the excess.

For each fitted-distance quartile, sum generating and background N counts
separately to obtain target ωC. The main comparison uses the error of the
near/far **log contrast** versus that target, together with the error of
log ωC pooled over all distances. Also report middle bands, bias, empirical
failure rates, and how much of the expected excess is recovered. Pooling
is over pairs within an alignment. Resample entire replicates within
dataset and scenario for paired uncertainty. Never resample branch pairs
as if independent. Report any zero-sum failure without pseudocounts.
A distance-independent rescaling cannot change the near/far ratio.

Compare the codon and empirical_all references, the N-only urn with and
without its posterior second moment, and changes to the latter from
whole-sequence, tree-distance and contact-based adjustments. Do not select
a slope by the amount of flattening. The previous site-conditioned
exponential calibration preserves the training mean by site. Its more
conservative variant estimates the contact coefficient after profiling
out training pair totals. Include an intercept-only calibration to
distinguish the effect of changing absolute scale. S expectations,
inferred ancestors and fitted branch lengths can depend on all tips.

Use disjoint pilot seeds below 110000 for implementation checks. The
first panel uses seeds 110001–110096 on PEPC and 120001–120096 on PGK.
The single-rate refit is ECMK07+F. Treat any model developed using these
results as exploratory until tested with fresh seeds. Subsequent
stress tests should vary the fit and use independent validation streams.
This design tests synthetic effects on two scaffolds. It is not a
mechanistic model of adaptive evolution or a calibration of P values.
