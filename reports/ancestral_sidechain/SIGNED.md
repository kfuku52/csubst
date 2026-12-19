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
