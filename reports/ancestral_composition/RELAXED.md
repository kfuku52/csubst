# Does packing substitute for a larger coefficient on variability?

All 38 VAP fits for both ordinary count baselines reached the bound on V,
the training-site variability. This raises the same concern as the
[bound on decay rates](../ancestral_enzymes/SLOPES.md). Specify a sensitivity
analysis before summarizing the initial held-out comparisons or evaluating
the additional 30 proteins. Keep the [original analysis](PROTOCOL.md) fixed.

## Comparisons

For the centered rank v in [−½, ½], fit VA, VAP and VAS as before, but
allow the coefficient on V to span [−log(100), log(100)]. Keep the A,
P and S bounds at ±log(4). Compare the fitted VAP to this stronger
sequence-only control and to VAS, where S permutes the packing values.
Here and below V and A measure training variation in amino-acid states.
Even these two controls use the joint structural support mask.

As a second check permit a nonlinear dependence on V with the same
maximum change across ranks. Split the rank range at the quartiles.
For a quarter starting at t in {−½, −¼, 0, ¼}, use the column

    clip(v − t, 0, ¼) − clip(−t, 0, ¼).

Each column has a slope in [−log(100), log(100)]. Their sum is v. At
zero all columns are zero and no intercept is added. The fitted curve
is continuous and may change direction. Cap A, P and S as above. Use
one quarter of the original penalty for each V segment so that a linear
function has the same total penalty in either representation.

Preserve the original fold memberships, masks, normalizations, gene
weights, objectives, validation and evaluation panels. Look at gains
in site allocation, N counts, N/S conditional odds, absolute near/far
contrast and all-band dispersion separately. As a scale check compare
the resulting VA to the original VAP. These are sensitivity analyses.
No results from the new proteins are used to change any weights.

## Implementation

[relaxed.py](relaxed.py) uses the same compressed likelihood and
normalization as the primary study. The [additional weights](relaxed_weights.tsv)
cover 456 fits. Projected residuals were below 2.1 × 10⁻⁸. The wider linear
VA and VAP estimates never reached the larger limit. With all 37 genes
the weights on V, A, P became 3.318, 0.196, 0.663 in the ordinary urn and
3.958, 0.114, 0.610 for codon. The V spline can have large slopes on
individual segments. Both baselines reached the upper limit on the second
and fourth quarters of the VAP spline. This is a check on the chosen
form of the variability adjustment.

The [direct checks](check_learning.py) independently compute values,
gradients and optima for all six variations. Equal segment slopes
reproduce a single slope's loss and derivative, including the ridge
penalty. After generalizing the optimizer, re-estimating the original
684 vectors reproduced every byte of the primary file.

Reuse the [environment and data preparation](README.md#reproduction).

```sh
d=reports/ancestral_composition
python "$d/check_learning.py"
python "$d/relaxed.py" "$work/comp-train" "$work/relaxed-weights.tsv"
for panel in enzymes taxa replication
do
  case "$panel" in
    enzymes) root="$work/fits" ;;
    taxa) root="$work/other-fits" ;;
    replication) root="$work/replica-fits" ;;
  esac
  python "$d/predict_composition.py" "$panel" "$root" "$work/c-$panel" \
    "$d/weights.tsv" "$work/relaxed-$panel" --relaxed "$d/relaxed_weights.tsv"
  python "$d/evaluate_composition.py" "$panel" "$work/relaxed-$panel" \
    "$work/relaxed-summary-$panel" --relaxed --quality "reports/ancestral_$panel/quality.tsv"
done
```
