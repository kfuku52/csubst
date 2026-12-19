# Does the conclusion depend on using quartiles?

The absolute log near/far contrast gives the two extreme distance
groups equal influence. It can be very large when part of one group
has almost no N changes. The [four-band check](SUPPORT.md) still
depends on the cut points. Extend the [continuous N/S comparison](../structure_prior/distance_summary.py)
to the five panels and the separate [taxon follow-up](validation/nonmammals/README.md).
This is a diagnostic specified after seeing the quartile results.
No distance coefficient is used to modify the estimated counts.

## Plan

Use the same observations, expectations and held-out folds as in
[the structure comparisons](VALIDATION.md). Compare contact and
global against raw, the separate-limit, shared-limit and duplicated
fits against global, and the all-position direct VAP against VA,
VAS and all-position global. Keep the 35 additional proteins as the
main test. Use the 30 other proteins as a separate comparison and
retain the other samples as diagnostics. Verify all four bands and
the count and odds scores against the archived predictions.

Fit an offset logistic regression to the observed N and S match
counts y and z for each gene and prediction rule. Let e and f be
the corresponding expected counts. For distance x, maximize

    p = logistic(log e − log f + a + b x)
    L = sum [y log p + z log(1 − p)] .

Use fractional observations without continuity corrections. The
intercept absorbs a global level change. The primary x is the
midrank of parent distance, centered and divided by the number
of pairs. Ties share a value. A positive b describes increasing
relative N/S along the distance gradient. The second x is the
centered parent path length divided by its across-pair standard
deviation. It gives the log change per standard deviation.

Measure the reduction in |b|. Also measure the reduction in the
log score gained by adding the slope to the intercept alone,
divided by observed N. This second metric emphasizes the amount
of evidence for a remaining slope. It is descriptive. The pairs
share branches and inferred counts, so no likelihood-ratio test
or independent-pair errors are appropriate.

Report structural zeros, zero-mass cells, absence of variation and
separation. With a positive observation at a zero expectation,
leave the fit undefined. Exclude deterministic outcomes from the
likelihood when supported. Report both signed effects and
absolute slopes. Use common defined genes, 10,000 paired gene
bootstrap draws from seed 91183 and the earlier raw floor-one
and floor-five sensitivity subsets. Keep empty sets visible.

Check exact recovery of known slopes, sign reversal on channel
exchange, invariance to constant rescaling of either expectation,
ties, structural zeros, near separation and independent likelihood
optimization. Compare both this statistic and the original quartile
contrast before attributing any improvement to the contact map.
