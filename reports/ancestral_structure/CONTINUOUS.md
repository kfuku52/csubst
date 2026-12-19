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

## Results

The distance trend decreased with the contact-only predictor on
both scales in all six samples and both baselines. All 24 intervals
for that comparison were positive. The **increment** from adding the
contacts to global divergence at the same total slope limit was small.
Of its 24 intervals, 20 included zero and four were entirely negative.
These are correlated checks on the same proteins, with multiple
comparisons and only two independent sets of held-out mammalian genes.

Mean absolute log-odds slopes using the midranks are shown below.
The final column is the reduction relative to global at a common
limit, with a 95% paired gene bootstrap interval.

| Proteins | Baseline | Raw | Contact | Global | Global + contact | Increment [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 35 | Urn | 0.66592 | 0.61176 | 0.48950 | 0.49078 | −0.00128 [−0.00773, 0.00498] |
| 35 | Codon | 1.04748 | 1.01088 | 0.89668 | 0.89894 | −0.00226 [−0.01133, 0.00692] |
| 30 | Urn | 0.69247 | 0.65337 | 0.54705 | 0.54710 | −0.00005 [−0.00650, 0.00664] |
| 30 | Codon | 0.79282 | 0.75054 | 0.59810 | 0.60217 | −0.00407 [−0.01193, 0.00303] |

Contact alone reduced the absolute slope for 32 of 35 urn estimates
and 25 of 35 codon estimates. The bounded addition to global helped
18 and 14 respectively, without reversing any slopes. In the urn
giving G and C separate limits reduced the mean by 0.01676 relative
to G alone. Duplicating G instead reduced it by 0.03672. The changes
were 0.01242 and 0.03757 with the codon baseline.

Using standardized path lengths, the bounded increments for the
35 proteins were −0.00071 [−0.00282, 0.00127] for the urn and
−0.00249 [−0.00521, −0.00016] for codon. The latter stayed negative
at the one-count and five-count floors. All four corresponding
intervals for the residual slope's log-score contribution (two
baselines and two axes) included zero. For the direct pair model
the incremental reduction from packing over VA on midranks was
0.00178 [−0.00790, 0.01168] for the urn and 0.00411
[−0.00375, 0.01259] for codon. These results are compatible with
the conclusion from [the grouped comparison](README.md).

## Reproduction

Use the [same software and six fit directories](README.md#再集計)
including the [additional nonmammalian fits](validation/nonmammals/README.md).
The [reconstruction](distance_inputs.py) verifies every profile's
original quartiles and scores, including [unrounded S expectations](precision_controls.tsv).
Run in a fresh workspace, keeping the directory names below. Use
`--resume` for the same inputs and implementation only.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_distance_trend.py"
for pair in enzymes/fits replication/replica-fits validation/validation-fits \
    taxa/other-fits outside/outside-fits validation_outside/new-taxa-fits
do
    sample=${pair%/*}
    python "$d/distance_inputs.py" "$sample" "$work/${pair#*/}" "$work/distance-$sample"
done
python "$d/evaluate_trend.py" "$work" "$work/trend-summary"
python "$d/check_trend_tables.py" "$work/trend-summary"
```

The [7,072 slope fits](trend_genes.tsv) used 136 gene-by-taxon
combinations, two baselines, 13 predictions and two axes. The same
439,361 pairs were informative for each baseline, without structural
zeros or empty observations. Every fit was finite and the maximum
normalized score residual was below 3.61 × 10⁻¹³. The
[numerical tests](check_distance_trend.py) verified 128 known slopes,
128 independent optimizations and 384 channel reversals and rescalings.
[Checking the archived tables](check_trend_tables.py) without arguments
uses the [5,184 comparisons](trend_effects.tsv). It reconciled 2,400
quartile effects with earlier results and reproduced 864 comparisons
by directly resampling genes. The two axes share the same quartile
statistics. Any one of these checks can be performed without original
sequence data by using the archived tables or the synthetic tests.
