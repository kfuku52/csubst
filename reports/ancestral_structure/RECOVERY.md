# Varying slopes with reconstruction and known generating contrasts

The [primary varying-slope fit](VALIDATION.md) selected V alone. The
smooth sensitivity check used V, A and P. Test the same frozen
coefficients against the generating quantities of the [paired rate
study](../ancestral_pair_traits/REFITS.md). This follow-up shares all
inputs and the earlier simulation design. The weights, earlier site
studies and details of the empirical samples are already known. Specify
the comparisons before calculating the new simulation predictions.

* Apply the same methods as in the five empirical panels, including
  the background-only local step, in the exact 256 reconstructed inputs
  of the [attenuation study](../ancestral_composition/SHRINK_REFITS.md).
  Use the 37-gene fits without gene omission and the fixed split of
  training and focal branches. Use the same global model with all
  available positions and the original unrounded references.
* Focus on absolute near/far log error and the entire centered log
  profile under the four-rate fit for rates and contact. Compare common
  VA versus global and the shared smooth VAP versus its VA and VAS
  controls, global and raw. Also include the L1 fit, including its
  expected equality between common VA and VAP, and individual
  background fits. Include the same N prediction and conditional site
  score changes per observed N. Do not force the overall focal level
  to be constant. Assess its absolute log error too.
* Check the paired shift from drift to signal, relative to the target
  shift, independently on each scaffold. Include the single-rate
  sensitivity check and differences in gain between the two rate fits.
  Repeat with known distances. Use the same paired seed resampling,
  count-score weighting and missingness rules as the attenuation study.
* Reuse earlier projections where possible and verify all common
  controls in each new replay. Recompute the first 24 available PEPC
  runs and check the 76 already implemented attenuation rows per run
  before combining results. Repeated numerical fits add no independent
  replicates. The original simulation has a contact effect in one arm
  but no explicit packing-dependent global slope. This exercise checks
  sensitivity to misspecification and the loss of genuine signals.
