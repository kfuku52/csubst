# Do contacts help because they allow a stronger overall decay?

In the [sister-excluded comparison](STANDARD.md), adding contact
divergence to whole-sequence divergence reduced the mean absolute log
ratio by 0.0171 for the empirical_all urn. The two nonnegative coefficients
each have the same upper bound. The combined model can apply twice
the decay of the original model when its two predictors coincide.
In the earlier inclusive clade holdouts, whole-sequence divergence alone
reached its upper limit in 280/555 N-only and 238/555 codon fits.
This motivates an exploratory comparison. Record the controls before
evaluating them. Keep all earlier fits, limits and reference values.

## Matched controls

Use the 37 [mammalian enzymes](PROTOCOL.md). Score the standard codon and
empirical_all expectations on the same clade pairs after excluding
sisters from both fitting and evaluation. Recover the existing count
and distance results under the original estimator. Verify coefficients
and carry out the following comparisons.

* Fit the site-conditional decay with the usual limit C = log(100)
  on whole-sequence divergence and on each added predictor (contact,
  linear neighbors or shuffled neighbors). Retain the same site support,
  training folds, observations and expectations throughout.
* As an additional negative control, supply the whole-sequence feature
  twice. This model can use any coefficient in [0, 2C]. Its prediction
  depends only on the sum of its two slopes. Check against independent
  one-dimensional optimization.
* For each added predictor impose a common upper limit C on the **sum**
  of the two coefficients. The individual coefficients stay nonnegative.
  Reuse the ordinary optimum if feasible. Otherwise minimize the same
  convex loss along the boundary where the sum equals C.
* As a stricter control, first estimate the ordinary whole-sequence slope
  on the training data. Fix the sum to this value and optimize the split
  between the global and local predictors. This allows a change in the
  spatial pattern without an increase in total slope. A fixed slope
  need not give a fixed amount of change on a given set of observations,
  because the divergence features have different distributions.

For each constraint compare the model adding contacts to the corresponding
whole-sequence and local controls. Report how often the limits bind, the
change in held-out count and allocation scores, conditional N/S odds,
near/far absolute log ratio and four-quartile dispersion. Use the same
paired resampling as in the original panel (10,000 draws of 37 genes).
Repeat scoring for the terminal subset. No optimization uses the test
distance trend. The primary diagnostics are specificity over both local
controls and preservation of the incremental benefit under the common
limit. This is a model comparison on the development panel and cannot
establish a biological target.
