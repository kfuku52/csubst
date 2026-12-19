# Does coefficient scale mask a useful contact term?

The [exchange fit](EXCHANGES.md) gives exactly zero weight to
contacts once whole-sequence divergence is included. A unit change
in a contact slope can produce a different change in the log odds
from a unit change in the global slope. Specifically, the archived
diagonal curvatures at zero differ between predictors. Test this
alternative explanation before interpreting the zero coefficient.
All panel results from the original fit are known. These are
exploratory sensitivity analyses.

Use the same normalized full exchange score and average over
37 training enzymes. For each competitor j in C, L, R obtain
the mean diagonal negative Hessian Hjj at zero. Transform its
predictor by sqrt(HGG / Hjj), so the local quadratic cost of a
unit change matches that of G. Keep the original G. Fit separate
two-term models on the training genes at the original common limits
of four and one. Compare three versions with the earlier exact fit.

* **Scaled** uses equal curvature and the original sum penalty.
* **Unpenalized** keeps the original coordinates with no penalty.
* **Both changes** uses equal curvature and no penalty.

Check the derivatives against the archived G-only fits and determine
whether the scaled C coefficient enters when each gene is omitted,
using the penalized objective. Fit the full coefficients without
deletions for prediction on the 30 and 35 different mammalian
proteins. Report coefficients in the original units as well as the
scale factors. Compare GC to G, GL and GR within each setting, with
the branch totals fixed. Require the gain over G to be specific to
structure, reproducible in both groups and present for both absolute
log near/far contrast and N score. Examine the four-band, N/S and
exchange scores as secondary diagnostics. Do not choose the scale,
limit or penalty from the results. Any promising setting would also
need independent testing for preservation of true contrasts.

## Results

Scale mattered for **selection**. At limit four with the original
penalty, scaling C by 2.5724 in the urn and 2.3138 in codon made
the derivative toward C positive for 37 of 38 training sets in
each case, including the full panel. At limit one this happened
in just one urn fit and 36 codon fits. The [derivatives](scale_omissions.tsv)
apply the chain rule at the exact optimum of G with C fixed at zero.
In the G-only fit the slope and its penalty stay the same under
rescaling C. At the boundary the feasible derivative accounts for
the amount of G that would have to be removed.

| Baseline | Scaled G, C | Unpenalized G, C | Both changes G, C |
| --- | ---: | ---: | ---: |
| Urn | 2.1260, 1.1993 | 2.8228, 1.1772 | 2.7471, 2.5697 |
| Codon | 1.8990, 2.3494 | 2.8291, 1.1709 | 2.4634, 3.5553 |

These are [full-panel weights](scale_weights.tsv) for GC in original
units. Limit four constrains the sum in **transformed** units. Linear
and random neighborhoods also received positive coefficients in these
fits. In the scaled and penalized comparison the mean change in absolute
log contrast relative to G alone favored G in every sample and baseline.
Positive values would favor GC. Intervals are 95% paired gene bootstrap
intervals as in the original study.

| Test proteins | Baseline | Contrast reduction | N log score change |
| --- | --- | ---: | ---: |
| 30 | Urn | −0.000740 [−0.001764, 0.000277] | 0.000057 [−0.000090, 0.000217] |
| 35 | Urn | −0.000009 [−0.000832, 0.000780] | 0.000132 [−0.000052, 0.000318] |
| 30 | Codon | −0.003519 [−0.005557, −0.001609] | 0.000084 [−0.000242, 0.000453] |
| 35 | Codon | −0.001404 [−0.003100, 0.000265] | 0.000392 [−0.000036, 0.000830] |

The four-band results also favored G in all four cases. All four
exchange-score intervals for GC versus G included zero. Against
the random control the scaled codon N score increased by 0.000581
on the 35 proteins but decreased by 0.000414 on the 30. Across the
three settings, two limits, two panels and two baselines, only one
of 24 GC vs G distance comparisons had a positive mean reduction.
That estimate, 0.000990 [−0.000511, 0.002604], applied to the
35-protein urn comparison with both changes and limit four.
The sign differed on the other 30 proteins. These correlated
comparisons test sensitivity. We found no reproducible advantage
of adding contacts for distance stability at fixed branch totals.

[Per-protein predictions](scale_genes.tsv) · [All comparisons and sensitivities](scale_effects.tsv)

## Check on known contrasts

The earlier projected estimates assign the same predictions to GC
and G. Test whether the nonzero coefficients here can recover known
differences, even without a consistent decrease in the empirical
distance contrast. Use every model above, unchanged, in the
[paired simulation](EXCHANGES.md#reproduction). Compare GC with G,
GL and GR for both scaffolds and both baselines, with four rates
and inferred distances first. Examine the rates and contact arms
separately, then the change from drift to signal. Keep the original
limits, true-distance ordering and single-rate fits as checks. Report
the paired seed intervals. The empirical results and the earlier
global and packing simulations are known at this stage.

The [replay](scale_recovery.py) checked 25,600 profiles. Relative
branch-total errors were below 2 × 10⁻¹³. Both shared predictors
reproduced the previous 128 mean and 64 shift records. The table
shows reductions in absolute log near/far error for scaled GC
relative to scaled G at limit four with the penalty, for four fitted
rates and inferred distances. Each 95% interval resamples 16 seeds.

| Scaffold | Estimator | Rate variation | Contact variation |
| --- | --- | ---: | ---: |
| PEPC | Urn | 0.01083 [0.00105, 0.02265] | 0.01316 [−0.01554, 0.04029] |
| PEPC | Codon | 0.02546 [0.00273, 0.05286] | −0.00006 [−0.05235, 0.05025] |
| PGK | Urn | 0.01223 [−0.01416, 0.04085] | 0.00244 [−0.02641, 0.03313] |
| PGK | Codon | 0.01774 [−0.03297, 0.07321] | −0.00492 [−0.05963, 0.05284] |

Across both limits and all three versions, the 24 GC versus G
intervals for the contact arm included zero. For the setting in
the table, all 16 comparisons with GL and GR also included zero
across the two arms. Thus even the two apparent gains for PEPC in
the rate arm do not establish a benefit specific to 3D contacts.

In the paired signal-minus-drift test, adding C reduced the estimated
shift in both scaffolds. For PEPC the estimates moved toward the
target 0.350, from 0.509 to 0.465 for urn and 0.525 to 0.416 for
codon. For PGK they moved further from 0.312, from 0.164 to 0.145
and 0.222 to 0.167 respectively. This test uses two generating
backgrounds. It cannot show how often a real structure will help.

[Mean errors](scale_recovery_means.tsv) ·
[Paired comparisons](scale_recovery_effects.tsv) ·
[Signal recovery](scale_recovery_shifts.tsv)

## Reproduction and checks

Start with the [exchange inputs and environment](EXCHANGES.md#reproduction).
The [full optimization](scale_exchange.py) checks each predictor's
score and curvature at zero, the original optimum for G, the boundary
derivatives, the first-order gap and exact reloading of every fitted
coefficient. [Independent fits](check_exact_exchange.py) now cover
320 gradients and 640 optima including the earlier unscaled checks.
The [test predictions](evaluate_scale.py) reproduce the raw and unit G
reference and retain the branch totals to relative error below 2 × 10⁻¹³.
After sharing the calculation between studies, the 152 previous
exact optima, 5,334 predictions and 4,200 effects reproduced byte
for byte.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_exact_exchange.py"
python "$d/scale_exchange.py" "$work" "$work/scale-fit"
python "$d/evaluate_scale.py" "$work" "$work/scale-fit/scale_weights.tsv" "$work/scale-summary"
python "$d/scale_recovery.py" "$work/paired" "$work/switch-replays" \
    --reference "$work/exchange-recovery" --out "$work/scale-recovery"
```
