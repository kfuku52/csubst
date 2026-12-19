# Attenuating weak background evidence

In the [finite-sample test](SAMPLING.md), a nonnegative slope fitted
with noisy background matches generated a near/far contrast even at
the correct site rates. The [direct pair predictions](../ancestral_pair_traits/README.md)
can also overshoot in individual proteins. Specify the following
experiment before examining the all-position and additional protein
comparisons. Keep their fixed methods and earlier adaptive fits intact.

## Rule

Use only background observations to calibrate a given test set. For
a vector of contributions u to a score at zero, one per codon site, use

    R(u) = max(0, 1 − sqrt(sum_i u_i²) / sum_i u_i)

when the sum is positive, and zero otherwise. This soft threshold
downweights scores concentrated at very few sites or with cancellations.
It is invariant to a common positive rescaling. A single site carrying
all the evidence gives zero. The root sum of squares is a noise proxy
under weak dependence across sites. Neither independence of sites nor
a null distribution is assumed for a statistical test.

* Use the [all-position controls](ALL_SITES.md). Write y for background
  observations, B for starting expectations and g for parental
  amino-acid divergence excluding the current site. At each site i,
  let G_i be its B-weighted mean g over valid background pairs.
  Calculate u_i = sum_p y_pi (G_i − g_pi) on those cells. Multiply
  the usual fitted global decay slope by R(u) and recompute its
  normalizers. This gives a new global profile A. Use no structural
  coordinates for this step.
* Use the site VA weights, without any structure, to define z_pi.
  Unsupported cells have z_pi = 0. Let Z_p be the A-weighted mean
  of z_pi in pair p. Fit t in [0,1] to the conditional allocation
  A_pi exp(t z_pi) within each background pair by maximizing its
  conditional log likelihood. Use t = 0 if uninformative. Compute
  v_i = sum_p y_pi (z_pi − Z_p) using all cells and set h = t R(v).
* Apply **the same h** to all site and pair coefficient vectors,
  including VA, VAP and VAS. Predict on the focal set with A and the
  existing fold normalizers. Thus a difference between VAP and VA
  cannot be due to choosing a different shrinkage strength using P.
  The conditional site estimate does not validate a corresponding
  response in pair totals. Transporting h to them is a hypothesis.

## Checks

1. Use 64 fresh replicates per PEPC and PGK scaffold starting at 910001
   and 920001. Use the original assignments and known parent states in
   the [finite-sampling design](SAMPLING.md). Include omitted, partial
   and correctly specified rates. Train on shared terminal matches or
   on their conditional means. Score the *expected* pair totals and
   site distributions on separate focal branches. Keep S exact. Compare
   unadjusted, full global, attenuated global, each with the corresponding
   fixed or attenuated site and direct predictors. Compare the change
   in absolute log near/far error for attenuated versus fixed direct
   VAP under the correct and omitted rates first. Include the other
   estimates, four-band error, Poisson divergence and the change due
   specifically to packing. Use 5,000 paired draws of seeds, RNG 91293.
2. Keep the previously specified real panels and the same gene splits
   and weights. Apply the rule within each calibration fold. Compare
   global and direct VAP with and without shrinkage and compare
   attenuated VAP with VA and VAS under both objectives. Report the
   same paired gene metrics and intervals as in the all-position check.
   These additional tests of the estimation rule are exploratory.
   They do not replace the prespecified tests of structural specificity.

When model expectations are already accurate, adding a fixed effect
can only harm expected log score. Lower loss there is useful only if
the procedure retains a meaningful gain in the misspecified model.
Absolute level, distance stability and prediction are separate criteria.
