# Should the S channel limit a structural correction?

In the [development examples](../ancestral_enzymes/STANDARD.md), contact
decay raised the predictive score for N counts even when the near/far
ratio moved farther away from one. A correction to the numerator can
amplify differences in the denominator. The following exploratory
estimator uses the two observed channels when choosing how much of a
precomputed structural change to apply. It never fits a function of tree
distance. Define it before looking at the main reconstructed panels or
the across-enzyme results.

## Estimator

Let B be an unadjusted N prediction and A a proposed N correction, both
positive on the same pairs. Let F be expected S. For each background
pair let y and s denote observed N and S. Fit a fractional binomial log
score conditional on their sum with

    logit(p) = log(B/F) + α + θ log(A/B),  0 ≤ θ ≤ 1
    loss = −sum[y log p + s log(1−p)].

For each θ, profile out α by matching the observed total N. The profile
loss is convex. Test its derivative at both endpoints and solve for a
zero in the interior. Return zero for a flat profile, a missing channel
or an incompatible structural zero. Deterministic outcomes with zero
expected mass in one channel carry no information about θ. Report the
reason for any fallback. This is a predictive score on dependent
fractional observations. No binomial sampling claim is needed.

Use B times (A/B) raised to θ as the new N estimate. Apply one constant
so its **background** sum equals that of B. A constant multiplier of A
does not affect the correction. The fitted α is a nuisance term and does
not set the focal level. This deliberately tests shape while preserving
the reference scale. The S expectation and the baseline allocation of N
among sites remain fixed. A fold-specific factor can still change a
pooled contrast between folds.

Calibrate contact and global predictions separately. For the incremental
estimate first calibrate the global prediction. Use that as the starting
B and the original contact prediction as A in the same operation. This
can return the fitted global prediction, interpolate between the two or
use the full normalized contact shape. Compare the same second step with
linear and shuffled proposals. All steps learn on the same background
only. The independent evaluation matters because the slope and the
original proposal reuse those training observations.

## Evaluation

* For both [standard baselines](../ancestral_enzymes/STANDARD.md) on the
  37 genes, compare the incremental contact model to the calibrated
  global model for held-out N/S odds. Also report the linear and random
  controls, pair count prediction and distance stability. Contrast contact
  alone with unadjusted and full-strength contact. Use the same folds,
  exclusions and gene resampling. Analyze both site-conditioned decay and
  bounded proposals. The primary sample excludes sisters from both
  fitting and evaluation. Check terminal pairs separately.
* On the [two simulation panels](../ancestral_transfer/PROTOCOL.md) use
  the stored training and focal predictions. The single-rate panel
  supplies decays for the N second-moment baseline. The four-category
  panel additionally supplies bounded proposals for that baseline, the
  internal-edge variant and the codon model. Evaluate absolute log errors
  against the generating levels and distance contrasts, and paired
  recovery of genuine focal excess. Compare the incremental step to
  global and to the same step using random or linear neighbors. Keep all
  complete blocks. Preserve the same uncertainty calculation.
* Check an interior planted weight, both bounds, a nuisance scale, absent
  channels, zero-support observations, test-set perturbation and the
  profile solution against direct joint optimization. Changing a
  prediction by a constant factor must leave results unchanged.

## Reproduction

Use the same software, seeds and files as in the [standard count
study](../ancestral_enzymes/STANDARD.md) and [paired
refits](../ancestral_transfer/README.md). Add `--profile-odds` to the
panel command, choosing a new results directory. The unadjusted analyses
are also exported. The new tables record changes in conditional odds,
N count scores, profile endpoints and the distribution of fitted weights.
The odds step preserves baseline proportions among sites, so its
allocation gain versus that baseline is identically zero wherever
defined. Exclude it from allocation comparisons.

```sh
c=reports/ancestral_coupling
d=reports/ancestral_enzymes
python "$c/check_odds.py"
python "$d/check_standard.py"
python "$d/standard.py" "$work/fits" "$work/predictions" "$work/coupled" \
  "$work/standard-odds" --profile-odds
python "$c/check_simulation_odds.py" "$work/single" "$work/four"
python "$c/simulation_odds.py" "$work/single" "$work/single-odds"
python "$c/simulation_odds.py" "$work/four" "$work/four-odds"
```

The [focal comparison command](USAGE.md) exposes this method as
`--profile_odds`. In the simulation comparisons, positive gains mean a
lower absolute log error for level and contrast or a higher score for
counts and conditional odds. Candidate and control means use the same
valid replicates. Use the paired recovery tables to check whether an
apparent gain in a null setting also preserves a genuine excess.

## Development check

On [the two earlier examples](odds_development.tsv) the global and
contact urn decays were both retained at full strength for their
separate fits. The incremental step kept global unchanged on PEPC.
On PGK it moved the ordinary urn ratio from 1.320 to 1.314 but slightly
reduced the conditional log score gain, from 0.00948 to 0.00900 per
observed N match. The ordinary PEPC codon contact ratio changed from
0.773 with full decay to 0.781 with the calibrated decay. Its original
unadjusted ratio was 0.814. All values here use the sister exclusion.
The [coefficients](odds_development_weights.tsv) include the number of
folds with a flat proposal. Running the additional checks reproduced
the two standard gene and contrast tables byte for byte.

The numerical suite recovered a planted θ of 0.42, checked clipping
and constant scaling and agreed with joint optimization to 1e−6 in
40 random examples. Perturbing all withheld responses did not change
the predicted counts. The comparison command with all optional count
models and these two families of adjustments retained the original
PGK branch-pair predictions exactly.
