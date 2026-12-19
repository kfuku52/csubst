# Can a signed local effect transfer after removing persistent site differences?

The [two development proteins](ALLOCATION.md) gave negative initial
allocation slopes for the continuous mirrored 8 Å predictor. A negative
coefficient assigns **more** N matches where the spatially closer neighbor
is more divergent. This could reflect persistent variation in evolutionary
rates near a site. It need not imply that a change in the nearby residue
caused the focal substitution. Define this follow-up before reading the
panel summaries. The motivating development proteins stay out of all
coefficient selection.

Use the [same filtered pairs, whole-sequence baselines and exact offset
matches](SMOOTH.md). Fix Gaussian width at 8 Å. For each of the standard
codon and empirical_all references compare the following.

* The proposed nonnegative coefficient grid at this width.
* Both signs of 1/8, 1/4, 1/2, 1, 2 and 4, together with zero. Prefer
  smaller magnitude, then the positive sign when scores tie.
* The same signed search after subtracting each site's mean predictor
  among eligible background pairs. A pair is eligible at the site if
  it has the two parental distributions at the focal position and at
  least one complete matched offset. For each held-out clade combination
  compute the mean on pairs touching neither clade. Set the centered
  contrast to zero without support in either set. This removes a
  constant site effect exactly. It need not remove every rate effect.
* Repeat both signed searches using the matched random orientation
  from the smooth comparison. Keep the normalization of the predictions
  and the all-pair and terminal-only evaluations unchanged.

As in the original study, maximize mean per-gene allocation score on
all other genes, excluding all copies of the test gene after resampling.
Use the same 5,000 draws as the smooth comparison. The main question is
whether the centered signed model improves held-out allocation over its
orientation control and global decay. Compare the uncentered model with
the nonnegative fit, its orientation control and global decay. Report
changes in count score, N/S odds and absolute log near/far ratio as well.
This exploratory choice of sign and width was informed by the two examples.
An improvement on the real panel would require an independent replication.

## Orientation diagnostic

At zero tilt, for each pair p and site i form the residual

    R[p,i] = (y[p,i] − y[p,+] B[p,i] / B[p,+]) / y[+,+].

The derivative of allocation gain is the sum of R times the local
predictor. This derivative is linear in the **orientation** of every
matched offset because the denominator of the local contrast is
invariant to swapping its two distances. Compute the signed contributions
c[i,k] of each offset k at site i, retaining the same orientation across
all pairs. For the centered derivative apply the transpose of the linear
centering operation to R before computing the contributions.

Verify the sum of contributions against the direct derivative, its
realized randomized version against the stored swaps, and the uncentered
derivative against the [grid bounds](ALLOCATION.md). For independent fair
swaps at all eligible site-offset combinations, the conditional mean is
zero and the exact conditional standard deviation is √sum(c²). This
describes the spread of the orientation control given these data. The
randomized maps do not preserve a physical protein geometry or define a
biological sampling distribution. Report no P values for this comparison.

## Development results and a further control

On [the two examples](signed_development.tsv), removing the usual local
divergence at each site largely eliminated the negative direction. The
ordinary urn derivative changed from −0.00415 to +0.00102 in PEPC and
from −0.01218 to −0.00051 in PGK. The codon derivatives changed from
−0.00786 to +0.00202 and from −0.01166 to −0.00045. For comparison, the
conditional SD of the centered orientation control was 0.00105–0.00108
in PEPC and 0.00262–0.00263 in PGK.

Add a diagnostic before inspecting the signed or aggregate transfer
results on the 37 proteins. Apply only the **site mean from the other
clades**, with the same signed grid. Use zero when either the background
or focal pair has no support. Compare to the baseline, the corresponding
orientation control, and the uncentered predictor. The mean and centered
predictors sum to the uncentered predictor wherever both have support.
Only the latter two change with the focal pair's local divergence.
The background mean can still change between clade holdouts.

The additional background-only derivatives were −0.00517 (PEPC) and
−0.01167 (PGK) under the ordinary urn and −0.00988 and −0.01121 under
the codon model. The uncentered and centered derivatives reproduced
the earlier values exactly. The signs in the development examples are
consistent with the background component contributing most of the
negative direction. They do not establish better predictions in other
proteins or flatter distance profiles.

## Reproduction

Use the [smooth study inputs and software](SMOOTH.md). These commands
recompute the positive 8 Å curves and compare them with both the earlier
ordinary prediction and the fixed orientation control. A separate
calculation verifies the original derivative bounds. The scalar checks
compare the centering step with a full matrix, verify its transpose,
enumerate all 16 orientations for a nine-site example and recover
both a negative (−0.5) and a positive (+0.25) planted coefficient
from conditional mean allocations.

```sh
d=reports/ancestral_sidechain
python "$d/check_signed.py"
python "$d/signed.py" "$work/controls" "$work/smooth-controls" "$work/signed-controls" \
  --controls "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz"
python "$d/signed.py" "$work/fits" "$work/smooth-curves" "$work/signed-curves"
python "$d/evaluate_signed.py" "$work/signed-curves" "$work/signed-results" \
  --controls "$work/signed-controls"
```

## Results on the mammalian panel

[Per-gene selection](signed_selected.tsv) · [Effect estimates](signed_contrasts.tsv) ·
[Coefficient signs](signed_settings.tsv) · [Derivatives and swap diagnostics](signed_derivatives.tsv)

The centered signed predictor, the primary test, gave no reliable
allocation gain. A separate, persistent component predicted **where**
matches occurred within a pair. It did little for the estimated
number of matches in each pair or the near/far ωC ratio.

The table gives allocation gains per observed N match, averaged over
37 held-out genes. A larger value favors the named predictor. Intervals
use 5,000 gene resamples, reselecting coefficients in each draw. The
orientation controls here choose their own coefficient. All predictions
start with global decay. There are 142,440 pairs after removing sisters.

| Baseline | Predictor | Gain over global (95% interval) | Gain over corresponding swap |
| --- | --- | ---: | ---: |
| Urn | Raw | +0.00373 [−0.00048, 0.00753] | +0.00382 |
| Urn | Centered | −0.00009 [−0.00210, 0.00124] | −0.00025 |
| Urn | Background mean | +0.00758 [0.00360, 0.01145] | +0.00797 |
| Codon | Raw | +0.00255 [−0.00081, 0.00667] | +0.00283 |
| Codon | Centered | −0.00002 [−0.00204, 0.00119] | −0.00019 |
| Codon | Background mean | +0.00652 [0.00176, 0.01053] | +0.00713 |

On each leave-one-out training set both raw and background choices
were negative. All centered choices were positive. Fitting all genes
gave −4, −4 and +1 respectively for both references. The negative
coefficient reached the end of the search range. The sign here is
consistent with more N matches at sites where nearer neighbors are
typically **more divergent** than their mirrored controls.

For the background component the intervals against the orientation
control were [0.00402, 0.01234] for the ordinary urn and [0.00262,
0.01203] for codon. Allocation improved over global for 29 and 24 genes.
Restricting scores to terminal pairs gave gains of +0.00849 and +0.00742.
Across all pairs, count gains were +0.00010 and −0.00001. Reductions in
absolute log near/far ratio were +0.00026 [−0.00091, 0.00142] and
+0.00051 [−0.00029, 0.00139].

The mean raw derivatives were −0.00205 and −0.00183, with 30 negative
values in each panel. The corresponding mean background derivatives
were −0.00253 and −0.00226. Averaging these diagnostics excludes the
two development cases in the table. See the [rate experiments](RATES.md)
and [permutation controls](PERMUTATION.md) for a noncausal explanation.
The [separate taxon study](../ancestral_taxa/PROTOCOL.md) freezes the
same coefficients for both orientations to check transfer.
