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

## Implementation and development cases

[slopes.py](slopes.py) fits the existing nonnegative model and solves
the one-dimensional constrained problems by bracketing the derivative
of the conditional loss. For fixed total t and local slope b, the exponent
is −t G − b (X − G), where G denotes global divergence and X local
divergence. The loss curvature in b is a sum of within-site variances
of X − G weighted by observed site totals, hence is nonnegative.
When the unconstrained optimizer exceeds the common limit, an optimum
under that limit lies on its boundary. Use the original site normalization
in each case. Out-of-support cells retain the original prediction.

The [independent checks](check_slopes.py) compared 352 fits with direct
SLSQP minimization of negative log probabilities, including missing
support, uninformative sites and duplicated features. The common limit
was active on 58 of 96 trials. For each fitted background the objective
with a duplicate global feature also agrees with direct optimization
over [0, 2C]. The real-data code checks the two original models and
the unadjusted reference against the existing sister-filtered count
and distance scores, for all pairs and the terminal subset.

[Development values](slopes_development.tsv) below are absolute log
near/far ratios. No single version of the added contact term improved
all four comparisons to the original global fit.

| Gene | Baseline | Global | Duplicate global | Free contact | Common limit | Fixed sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEPC | empirical_all | 0.0426 | 0.0388 | 0.0489 | 0.0515 | 0.0456 |
| PGK | empirical_all | 0.2779 | 0.2657 | 0.3017 | 0.3073 | 0.2773 |
| PEPC | Codon | 0.4135 | 0.4135 | 0.3994 | 0.3994 | 0.4054 |
| PGK | Codon | 0.4220 | 0.4220 | 0.4492 | 0.4492 | 0.4234 |

## Reproduction

Use the [same data, environment and controls](STANDARD.md#reproduction)
as the standard comparison. A partial fit can be continued with
`--resume` under the same conditions.

```sh
d=reports/ancestral_enzymes
python "$d/check_slopes.py"
python "$d/slopes.py" "$work/controls" "$work/standard-development" "$work/slopes-controls" --controls
python "$d/evaluate_slopes.py" "$work/slopes-controls" "$work/slopes-controls-summary" --controls
python "$d/slopes.py" "$work/fits" "$work/standard-odds" "$work/slopes"
python "$d/evaluate_slopes.py" "$work/slopes" "$work/slopes-summary"
```
