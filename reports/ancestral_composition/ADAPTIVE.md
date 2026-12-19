# Estimating how much site and pair reweighting is supported

The [known-rate comparison](ORACLE.md) showed that even a useful site
model can overcorrect the near/far contrast. Estimate its strength on
background branches. Specify this adaptive comparison before testing it
on either the conditional simulations or empirical panels. The separate
30 proteins have not been used to select these methods.

## Two scalar fits

Use the frozen VA, VAP and VAS directions from the [protocol](PROTOCOL.md).
Each direction z is the linear combination of site predictors and is zero
on unsupported cells. Its input B is still the global divergence model.
Use only the designated background pairs for each of the following fits.
The global coefficient, site features and two scalar fits use the same
background data. Keep their performance evaluation on separate pairs.

1. Estimate t in [0, 1] by maximizing the conditional joint score for N
   matches in cells (pair, site). With total observations Y and initial
   expectation B, the change in score per N match is

       t × sum(y z) / Y − log(sum(B exp(t z)) / sum(B)).

   The derivative is the observed mean z minus its expectation under the
   tilted B. It decreases with derivative equal to minus the variance of z.
   Solve at the appropriate boundary or by bracketing the derivative. The
   **joint** method uses this t on the focal cells and preserves the total
   expected N in the fold. At t = 0 it returns the original prediction.
   Collapse supported training cells to one value per site, retaining a
   zero-feature category for the other cells.

2. The **split** method retains that site allocation within each pair but
   separately calibrates the pair totals. Let d[p] be the log change in the
   pair expectation, log(sum_i B[p,i] exp(t z[p,i]) / sum_i B[p,i]). Fit
   another coefficient u in [0, 1] by the same formula on pairs, using
   their N counts and d in place of z. Predict the focal pair totals as
   B[p,+] exp(u d[p]) rescaled to preserve total focal N. Thus u = 0
   preserves every pair's original ωC while permitting a different
   allocation among sites. u = 1 gives the joint method.

Choose zero on a flat or empty objective. Do not use distance bands or
focal outcomes for either fit. A structural zero with positive
observations has no finite log score. Fail for such a joint fit and
report missing scores separately if only the S reference is incompatible.
No background pairs cross the focal clades. The usual limitations of
reusing a reconstructed alignment and reference rate estimates apply.
Small background samples and shared branches may make u especially noisy.

## Evaluation

* Leave the [known-rate samples](ORACLE.md) unchanged, including both
  assignments. Verify the earlier fixed predictions, recovery of the exact
  reference when all rates are supplied and invariance of site allocation
  to u. Compare joint VAP with fixed VAP and split VAP with joint VAP.
  For each method compare VAP with VA and VAS. Check pair and site
  log scores and near/far log error separately. The parameter estimator
  is allowed to see conditional expected N on the background in this
  experiment. This eliminates sampling noise.
* Apply these same comparisons to 37, 17 and 30 proteins with the original
  control weights, uncertainty calculations and background assignments.
  Keep the original method and the wider variability comparison distinct.
  Use unrounded counts. Report the distribution of t and u. For a useful
  ωC correction seek lower near/far and all-band dispersion with improved
  pair score over the sequence and shuffled controls. A gain confined
  to site allocation would support a site predictor alone.

## Conditional results

[Adaptive means](adaptive_known_means.tsv) · [Paired effects](adaptive_known_effects.tsv)

Under the original assignment the method could turn off all extra
reweighting at the correct rates and keep most or all of it when rates
were omitted. At the intermediate setting, shrinking the pair totals
separately reduced error substantially. Mean absolute log near/far
errors on the 64 draws per scaffold are below. The last two columns
are mean VAP strengths for sites and pair totals.

| Scaffold | Rates | Global | Fixed VAP | Joint VAP | Split VAP | Mean t | Mean u |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | Omitted | 0.11774 | 0.04146 | 0.04146 | 0.04146 | 1 | 1 |
| PEPC | Partial | 0.03771 | 0.02966 | 0.00972 | 0.00151 | 0.691 | 0.793 |
| PEPC | Exact | 0 | 0.05423 | 0 | 0 | 0 | 0 |
| PGK | Omitted | 0.06951 | 0.01707 | 0.01707 | 0.01644 | 1 | 0.976 |
| PGK | Partial | 0.02172 | 0.03340 | 0.01630 | 0.00344 | 0.690 | 0.594 |
| PGK | Exact | 0 | 0.04786 | 0 | 0 | 0 | 0 |

With rates partially specified, the extra near/far reductions against
split VA were only +0.00005 [−0.00014, 0.00025] and +0.00029
[−0.00020, 0.00077]. Site allocation gains from adding packing
remained +0.01634 and +0.02962 per N match. These are results with
exact background expectations. See the [sampling experiment](SAMPLING.md)
for the consequences of fitting the same rule from finite observations.

Use the [same inputs and software](ORACLE.md#reproduction). The
`--adaptive-reference` check requires every original prediction to
match exactly and the allocation scores to agree between the joint
and split methods. The independent numerical check covers 80 simulated
problems, direct scalar optimization, planted t and u, and unsupported
or zero-mass cells.

```sh
d=reports/ancestral_composition
python "$d/check_adaptive.py"
python "$d/known_rates.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" "$work/adaptive.tsv" --adaptive
python "$d/evaluate_known.py" "$work/adaptive.tsv" "$work/adaptive-summary" --adaptive-reference "$work/known.tsv"
```

## Empirical implementation

[apply_adaptive.py](apply_adaptive.py) fits the strength of each of the
three frozen directions on each background and verifies the original
estimators against their saved values. These fits use the same global
expectation on the background and focal sets, with a single coefficient
learned on background data. The two sets are kept separate throughout
score calculation. The pair strength changes only the row totals. The
[evaluation](evaluate_adaptive.py) checks equality of the allocation
gains for the corresponding two variants before excluding these
deterministic differences. Use the [same source environment and input
directories](README.md#reproduction) as the fixed study.

```sh
d=reports/ancestral_composition
for panel in enzymes taxa replication
do
  case "$panel" in
    enzymes) root="$work/fits" ;;
    taxa) root="$work/other-fits" ;;
    replication) root="$work/replica-fits" ;;
  esac
  python "$d/apply_adaptive.py" "$panel" "$root" "$work/comp-$panel" "$work/adaptive-$panel"
  python "$d/evaluate_adaptive.py" "$panel" "$work/adaptive-$panel" \
    "$work/adaptive-summary-$panel" --quality "reports/ancestral_$panel/quality.tsv"
done
```

## Empirical results

In 450 folds of the 30 new proteins the [mean fitted VAP
strengths](strengths.tsv) t and u were 0.878 and 0.572 for the urn and
0.887 and 0.670 for codon. For the 430 and 426 folds with t above
zero the corresponding mean u was 0.599 and 0.708. These background
fits supply substantially different amounts of shrinkage to the
location and total of matches.

The [paired gene estimates](contrasts.tsv) show the following changes
from adding packing to each adaptive VA. Positive values mean an
improvement. The conditional allocation changes for joint and split
are identical up to floating-point precision.

| Baseline and adjustment | Site allocation | N per pair | Near/far |
| --- | ---: | ---: | ---: |
| Urn, joint | 0.04030 | 0.00046 [0.00003, 0.00096] | 0.00218 [−0.00136, 0.00562] |
| Urn, split | 0.04030 | 0.00027 [−0.00015, 0.00074] | 0.00101 [−0.00193, 0.00380] |
| Codon, joint | 0.04091 | 0.00030 [0.00002, 0.00061] | 0.00075 [−0.00108, 0.00253] |
| Codon, split | 0.04091 | 0.00034 [0.00009, 0.00064] | 0.00122 [−0.00021, 0.00272] |

Relative to **fixed VAP**, the split estimator increased the absolute
near/far contrast by 0.00322 for the urn and 0.00103 for codon.
Allocation changed by 0.00716 [−0.00146, 0.01757] and 0.00875
[−0.00270, 0.02400]. The extra strength fit gave no clear improvement
in distance stability on the additional proteins.
