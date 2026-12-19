# Estimating how much site and pair reweighting is supported

The [known-rate comparison](ORACLE.md) showed that even a useful site
model can overcorrect the near/far contrast. Estimate its strength on
background branches. Specify this adaptive comparison before testing it
on either the conditional simulations or empirical panels. The separate
30 proteins have not been used to select these methods.

## Two scalar fits

Use the frozen VA, VAP and VAS directions from the [protocol](PROTOCOL.md).
Each direction z is the linear combination of site predictors and is zero
on unsupported cells. Its input B is still the global divergence model.
Use only the designated background pairs for each of the following fits.
The global coefficient, site features and two scalar fits use the same
background data. Keep their performance evaluation on separate pairs.

1. Estimate t in [0, 1] by maximizing the conditional joint score for N
   matches in cells (pair, site). With total observations Y and initial
   expectation B, the change in score per N match is

       t × sum(y z) / Y − log(sum(B exp(t z)) / sum(B)).

   The derivative is the observed mean z minus its expectation under the
   tilted B. It decreases with derivative equal to minus the variance of z.
   Solve at the appropriate boundary or by bracketing the derivative. The
   **joint** method uses this t on the focal cells and preserves the total
   expected N in the fold. At t = 0 it returns the original prediction.
   Collapse supported training cells to one value per site, retaining a
   zero-feature category for the other cells.

2. The **split** method retains that site allocation within each pair but
   separately calibrates the pair totals. Let d[p] be the log change in the
   pair expectation, log(sum_i B[p,i] exp(t z[p,i]) / sum_i B[p,i]). Fit
   another coefficient u in [0, 1] by the same formula on pairs, using
   their N counts and d in place of z. Predict the focal pair totals as
   B[p,+] exp(u d[p]) rescaled to preserve total focal N. Thus u = 0
   preserves every pair's original ωC while permitting a different
   allocation among sites. u = 1 gives the joint method.

Choose zero on a flat or empty objective. Do not use distance bands or
focal outcomes for either fit. A structural zero with positive
observations has no finite log score. Fail for such a joint fit and
report missing scores separately if only the S reference is incompatible.
No background pairs cross the focal clades. The usual limitations of
reusing a reconstructed alignment and reference rate estimates apply.
Small background samples and shared branches may make u especially noisy.

## Evaluation

* Leave the [known-rate samples](ORACLE.md) unchanged, including both
  assignments. Verify the earlier fixed predictions, recovery of the exact
  reference when all rates are supplied and invariance of site allocation
  to u. Compare joint VAP with fixed VAP and split VAP with joint VAP.
  For each method compare VAP with VA and VAS. Check pair and site
  log scores and near/far log error separately. The parameter estimator
  is allowed to see conditional expected N on the background in this
  experiment. This eliminates sampling noise.
* Apply these same comparisons to 37, 17 and 30 proteins with the original
  control weights, uncertainty calculations and background assignments.
  Keep the original method and the wider variability comparison distinct.
  Use unrounded counts. Report the distribution of t and u. For a useful
  ωC correction seek lower near/far and all-band dispersion with improved
  pair score over the sequence and shuffled controls. A gain confined
  to site allocation would support a site predictor alone.
