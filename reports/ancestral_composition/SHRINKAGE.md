# Attenuating weak background evidence

In the [finite-sample test](SAMPLING.md), a nonnegative slope fitted
with noisy background matches generated a near/far contrast even at
the correct site rates. The [direct pair predictions](../ancestral_pair_traits/README.md)
can also overshoot in individual proteins. Specify the following
experiment before examining the all-position and additional protein
comparisons. Keep their fixed methods and earlier adaptive fits intact.

## Rule

Use only background observations to calibrate a given test set. For
a vector of contributions u to a score at zero, one per codon site, use

    R(u) = max(0, 1 − sqrt(sum_i u_i²) / sum_i u_i)

when the sum is positive, and zero otherwise. This soft threshold
downweights scores concentrated at very few sites or with cancellations.
It is invariant to a common positive rescaling. A single site carrying
all the evidence gives zero. The root sum of squares is a noise proxy
under weak dependence across sites. Neither independence of sites nor
a null distribution is assumed for a statistical test.

* Use the [all-position controls](ALL_SITES.md). Write y for background
  observations, B for starting expectations and g for parental
  amino-acid divergence excluding the current site. At each site i,
  let G_i be its B-weighted mean g over valid background pairs.
  Calculate u_i = sum_p y_pi (G_i − g_pi) on those cells. Multiply
  the usual fitted global decay slope by R(u) and recompute its
  normalizers. This gives a new global profile A. Use no structural
  coordinates for this step.
* Use the site VA weights, without any structure, to define z_pi.
  Unsupported cells have z_pi = 0. Let Z_p be the A-weighted mean
  of z_pi in pair p. Fit t in [0,1] to the conditional allocation
  A_pi exp(t z_pi) within each background pair by maximizing its
  conditional log likelihood. Use t = 0 if uninformative. Compute
  v_i = sum_p y_pi (z_pi − Z_p) using all cells and set h = t R(v).
* Apply **the same h** to all site and pair coefficient vectors,
  including VA, VAP and VAS. Predict on the focal set with A and the
  existing fold normalizers. Thus a difference between VAP and VA
  cannot be due to choosing a different shrinkage strength using P.
  The conditional site estimate does not validate a corresponding
  response in pair totals. Transporting h to them is a hypothesis.

## Checks

1. Use 64 fresh replicates per PEPC and PGK scaffold starting at 910001
   and 920001. Use the original assignments and known parent states in
   the [finite-sampling design](SAMPLING.md). Include omitted, partial
   and correctly specified rates. Train on shared terminal matches or
   on their conditional means. Score the *expected* pair totals and
   site distributions on separate focal branches. Keep S exact. Compare
   unadjusted, full global, attenuated global, each with the corresponding
   fixed or attenuated site and direct predictors. Compare the change
   in absolute log near/far error for attenuated versus fixed direct
   VAP under the correct and omitted rates first. Include the other
   estimates, four-band error, Poisson divergence and the change due
   specifically to packing. Use 5,000 paired draws of seeds, RNG 91293.
2. Keep the previously specified real panels and the same gene splits
   and weights. Apply the rule within each calibration fold. Compare
   global and direct VAP with and without shrinkage and compare
   attenuated VAP with VA and VAS under both objectives. Report the
   same paired gene metrics and intervals as in the all-position check.
   These additional tests of the estimation rule are exploratory.
   They do not replace the prespecified tests of structural specificity.

When model expectations are already accurate, adding a fixed effect
can only harm expected log score. Lower loss there is useful only if
the procedure retains a meaningful gain in the misspecified model.
Absolute level, distance stability and prediction are separate criteria.

## Reproduction

Use the [same reference fits](ALL_SITES.md#reproduction), the
[nonmammalian replication fits](../ancestral_replication/nonmammals/README.md),
and the [PEPC and PGK coordinates](ORACLE.md#reproduction) with CSUBST
1.19.14 at b058daa. Computations used Python 3.12.15, NumPy 2.5.5,
pandas 3.1.2 and SciPy 1.18.1 on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_shrinkage.py"
python "$d/shrink_simulation.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" "$work/shrink-main.tsv"
python "$d/evaluate_shrink_simulation.py" "$work/shrink-main.tsv" "$work/shrink-main-summary"
for panel in enzymes taxa replication outside
do
  case "$panel" in
    enzymes) root="$work/fits" ;;
    taxa) root="$work/other-fits" ;;
    replication) root="$work/replica-fits" ;;
    outside) root="$work/outside-fits" ;;
  esac
  python "$d/predict_shrinkage.py" "$panel" "$root" "$work/shrink-$panel"
done
python "$d/evaluate_shrinkage.py" "$work" "$work/all-summary" "$work/outside-summary" "$work/shrink-summary"
python "$d/compare_strengths.py" "$work/fits" "$work/other-fits" "$work/replica-fits" \
    "$work/outside-fits" "$work/crossed"
```

[Numerical checks](check_shrinkage.py) compare the derivative fit to
direct optimization on 60 small examples, compute each score explicitly
and check the zero-evidence cases. The [simulation](shrink_simulation.py)
retains the change in predicted total under global decay. Changes in
count and joint log score must equal the differences in Poisson
divergence including this term. Under the correct rates with exact
training means, all attenuated predictions must equal the true means.
The [empirical calculations](predict_shrinkage.py) repeat the six
original fixed methods within each holdout. Their [comparison](evaluate_shrinkage.py)
checks the original totals, four quartiles and predictive scores before
summing the paired differences. Strengths are averaged over folds within
each gene. The proportion of zero strengths refers to calibration folds.

## Simulation results

The 128 new seeds yielded 11,520 comparisons including controls. The
mean number of sampled background matches was 209.7 in PEPC and 24.6
in PGK. With known rates and exact training means the global and
transferred effects were both exactly zero. In the global score we
subtract the site-conditional fitted mean before computing each
contribution. This is algebraically equivalent to the equation above.
It avoids spurious nonzero reliability diagnostics from cancellation
when y equals B. A replay of all seeds changed no predicted loss by
more than 6 × 10⁻¹⁴.

The table shows mean absolute log near/far error against known conditional
means, using sampled matches for calibration. The last column is the
paired decrease in error from attenuating direct VAP, relative to fixed
direct VAP including its ordinary global coefficient.

| Scaffold | Rate classes in B | Raw | Global | Fixed VAP | Damped VA | Damped VAP | Gain [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | Known | 0 | 0.0522 | 0.2486 | 0.0074 | 0.0075 | 0.2410 [0.2241, 0.2578] |
| PEPC | Partial | 0.0360 | 0.0589 | 0.2495 | 0.0186 | 0.0207 | 0.2288 [0.2114, 0.2462] |
| PEPC | Omitted | 0.1148 | 0.0921 | 0.1586 | 0.0193 | 0.0256 | 0.1330 [0.1169, 0.1495] |
| PGK | Known | 0 | 0.1059 | 0.2741 | 0.0217 | 0.0220 | 0.2521 [0.2215, 0.2847] |
| PGK | Partial | 0.0215 | 0.1127 | 0.2636 | 0.0317 | 0.0325 | 0.2311 [0.1994, 0.2658] |
| PGK | Omitted | 0.0696 | 0.1300 | 0.1866 | 0.0428 | 0.0388 | 0.1478 [0.1122, 0.1865] |

The rule suppressed much of the artificial trend introduced by fixed
weights. With known rates h was zero for 57 of 64 PEPC and 52 of 64
PGK seeds. With omitted rates its mean increased to 0.584 and 0.279.
Under omitted rates the damped VAP adjustment lowered four-band RMS
from 0.0422 to 0.0104 for PEPC and from 0.0266 to 0.0162 for PGK
relative to raw. The improvement from **packing** over damped VA in
the near/far contrast went in opposite directions, −0.0063 in PEPC
and 0.0040 in PGK. The site model gained 0.0419 and 0.0380 in
conditional allocation score from packing under omitted rates.

Even the damped adjustments harm a correct reference, and in PGK with
partially specified rates the damped direct model still increased
error over raw. The improvement under omitted rates left the pooled
log errors near 0.40 and 0.47. This known-parent test is a check on
finite calibration and rate misspecification. It cannot validate
reconstruction, a novel selective signal or the empirical urn.

[Population losses](shrink_sim_means.tsv) · [Calibration summaries](shrink_sim_strengths.tsv) ·
[Paired differences](shrink_sim_effects.tsv)

## Empirical results

Attenuation increased the distance contrast in all four real panels
for both baselines. The table uses direct VAP and the same samples
with and without attenuation. A positive change in the last column
would be a reduction in mean absolute log near/far contrast. Intervals
use paired resampling of genes.

| Panel | Baseline | Fixed | Attenuated | Reduction [95%] |
| --- | --- | ---: | ---: | ---: |
| 37 mammalian enzymes | Urn | 0.29745 | 0.37983 | −0.08237 [−0.12310, −0.03897] |
| 37 mammalian enzymes | Codon | 0.26391 | 0.31409 | −0.05018 [−0.08222, −0.01673] |
| 17 nonmammalian enzymes | Urn | 0.93733 | 1.06564 | −0.12831 [−0.22480, −0.02128] |
| 17 nonmammalian enzymes | Codon | 1.14251 | 1.29401 | −0.15150 [−0.24008, −0.04451] |
| 30 other mammalian proteins | Urn | 0.40625 | 0.47227 | −0.06602 [−0.12044, −0.00879] |
| 30 other mammalian proteins | Codon | 0.42410 | 0.49678 | −0.07268 [−0.11334, −0.02785] |
| 8 other nonmammalian proteins | Urn | 2.59000 | 2.79162 | −0.20161 [−0.35013, −0.05009] |
| 8 other nonmammalian proteins | Codon | 2.89328 | 3.13004 | −0.23676 [−0.35303, −0.13488] |

In the 30 other mammalian proteins the mean global slope fell from
2.879 to 0.947 under the urn and from 3.149 to 1.157 for codon.
The mean local coefficient multipliers were 0.681 and 0.682. Global
decay alone changed from 0.44262 to 0.51515 and from 0.44440 to
0.52405 in the same distance metric. The N score difference between
attenuated and fixed direct VAP was −0.00562 [−0.01254, 0.00075] and
−0.00366 [−0.00756, 0.00025] per observed N match.

The [subsequent 2 × 2 check](SHRINK_REFITS.md) separates the two
changes while holding h fixed. Relative to ordinary direct VAP the
following are **increases** in the distance metrics on these 30
proteins. In both cases lower is preferable.

| Component attenuated | Urn near/far | Codon near/far | Urn four-band RMS | Codon four-band RMS |
| --- | ---: | ---: | ---: | ---: |
| Global only (`slope_`) | 0.04886 | 0.06227 | 0.01462 | 0.01618 |
| Direct only (`local_`) | 0.01071 | 0.00693 | 0.00224 | 0.00192 |
| Both (`damped_`) | 0.06602 | 0.07268 | 0.01928 | 0.01928 |

With global decay unchanged, attenuating only the direct correction
changed N and N/S prediction scores by −0.00135 and −0.00128 under
the urn and by −0.00015 and −0.00158 for codon. The contrast still
increased, with most of the increase under full attenuation associated
with the global step. The favorable results with known parents do
not transfer to distance stability on these reconstructed data.
The smallest panel is especially [sensitive to low counts](../ancestral_structure/SUPPORT.md).

[Gene estimates](shrink_genes.tsv) · [Background strengths](shrink_strengths.tsv) ·
[Paired estimates](shrink_contrasts.tsv) · [Sensitivity to fit flags](shrink_sensitivity.tsv) ·
[Crossed predictions](crossed_genes.tsv) · [Crossed comparisons](crossed_contrasts.tsv)
