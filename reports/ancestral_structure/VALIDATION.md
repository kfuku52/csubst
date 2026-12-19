# A held-out test of packing-dependent decay

The [all-site comparison](../ancestral_composition/ALL_SITES.md) and
[position controls](../ancestral_composition/PLACEMENT.md) suggest
packing helps with the location of matches, with little effect on the
distance trend. Their site multipliers are constant across pairs in a
fold. A more direct hypothesis is that the decline in compatibility as
parents diverge differs between tightly and loosely packed sites.
Specify a varying-slope estimator and an additional separate sample
before fitting the estimator or determining which proteins qualify.

## Estimator

Use the [same global divergence](../ancestral_composition/ALL_SITES.md)
g, unrounded observations y and expectations B, branch exclusions,
clade folds and V, A, P, S ranks. Fit a single decay coefficient s on
the background as before in [0, log(100)]. Preserve the **mean** slope
to separate a structural effect from merely allowing greater decay.
At site i with a usable background expectation let

    w_i = sum_p B_pi
    z_i = x_i − sum_j w_j x_j / sum_j w_j
    b_i = s (1 + z_i · θ),     sum_j |θ_j| ≤ 1
    D_i = sum_p B_pi exp(−b_i g_pi) / w_i
    E_pi = B_pi exp(−b_i g_pi) / D_i .

Sums over p use valid background pairs at the site. The application of
the last line uses the test pairs with the same D. Unsupported cells and
sites without background expectation keep their original predictions.
Missing ranks are neutral before centering. If no supported mass is
available, keep B unchanged. Each slope lies between zero and 2s. Its
weighted mean equals s. This fixes the average coefficient but permits
changes to the total prediction on the test set. Each training site's
expected total is preserved. Observed counts and expected S stay fixed.
No branch lengths or near/far labels are used for fitting the adjustment.

## Training

Use one constrained Newton step from constant decay in the conditional
likelihood given each training site's total N. Denote the site mean and
variance of g under B exp(−s g) by m_i and v_i. Let Y be the total
usable background N and y_i its site totals. The step maximizes

    U · θ − ½ θᵀ (H + 0.0001 I) θ
    U = s sum_i z_i sum_p y_pi (m_i − g_pi) / Y
    H = s² sum_i y_i v_i z_i z_iᵀ / Y .

Use zero statistics if Y or s is zero. Use a common step for the
primary comparison. Average U and H over folds within each training
gene, then equally over the 37 mammalian enzymes. For the two enzyme
panels omit the corresponding gene entirely when estimating the common
step. Freeze it for application to other genes. As a sensitivity analysis
fit the same step using each background alone. Compare VAP with VA and
VAS for both rules. Include P and S alone. The VAS and S controls use
the existing position permutation (seed 5083). Also report the
constant-slope and unadjusted references.

The step uses the local curvature of the conditional score. Check
its derivatives against the actual conditional likelihood by finite
differences, optimization against an independent constrained solver,
recovery of constant decay at zero, invariance to changes of held-out
observations, slopes and training masses. Record the frequencies of
zero slopes and of the original upper bound.

## Additional sample

Extend the [protein screen](../ancestral_replication/PROTOCOL.md)
in its existing accession order. Use the same UniProt sequence table,
UCSC sequences, 48 reference enzymes, quality filters and greedy
sequence identity threshold. Check that the first 96 retained
candidates reproduce the original screen exactly. Keep using **all**
of them as redundancy controls, even those without an eligible
structure. Consider the next 96 passing sequences, positions 97–192.
Obtain human X-ray coordinates with the same PDBe and RCSB criteria,
retaining every eligible protein and recording all exclusions. Recreate
the sample from its locked manifest. Refit ECMK07+F+R4 on the mammalian
trees with seed 547101 plus the zero-based index among these new 96,
run both CSUBST references and check counts and likelihood flags. Use
all genes in the primary sample. Repeat without flagged fits if any.
This separates gene identities while reusing the same species, sources
and analytical pipeline. Homology is still possible.

## Evaluation

The primary test on the additional sample uses the empirical_all urn.
Compare **common VAP** with common VA for reduction in absolute log
near/far ωC contrast and improvement in the pair N log score. Check
both against the VAS and global references and examine the codon
results alongside. Positive paired effects on both main outcomes and
consistent directions across controls and baselines would support
further investigation. Also measure centered four-band log RMS,
conditional N/S and allocation scores. Compare pair totals and site
assignments separately for the frozen all-site VA, VAP and VAS from
the earlier work. Check the repeated position controls, including
the raw allocation reference. Include the 8 Å contact-only correction,
matched global decay, their combination, a shared slope limit and the
duplicate global control. The earlier four panels are exploratory
for the new estimator.

Use the same paired bootstrap of genes (10,000 draws, seed 91183),
quartile ties, common finite supports, and explicit reporting of
undefined comparisons. Keep these samples separate. There is no
oracle for real-data ωC. A reduction in the distance contrast alone
will not establish accuracy or change any CSUBST default.

## Sensitivity to the constraint

The [frozen primary weights](varying_weights.tsv) at 40045b2 give
θ = (1, 0, 0) to within 5 × 10⁻¹⁶ for every VAP and VAS fit on the
37 genes and every deletion of a gene. VA uses the same solution.
Thus the primary comparison cannot distinguish the two predictors
in a new protein. Retain this result and test the effect of using a
constraint with a smooth boundary. Record this follow-up after the
training fits and the ALDOA implementation check, before assessing
the panel-wide outcomes or fitting the additional 35 proteins.

Replace the L1 constraint with ||θ||₂ ≤ 1/√3 for the **shared**
VA, VAP and VAS comparisons. The same radius is used in each case.
With at most three predictors this still implies the L1 constraint,
so all slope bounds and site normalizations remain valid. Use exactly
the same gradient, curvature, ridge term, splits and comparisons as
before, including comparison with the shuffled control. Keep separate
the results for the prespecified estimators and this sensitivity
analysis. This check addresses selection of just one predictor at
a vertex. It also changes the largest possible single coefficient.

## Implementation and verification

[The implementation](varying.py) solves the primary quadratic by
checking each face of the unit L1 ball, including its vertices.
The smooth version solves a one-dimensional equation for the Lagrange
multiplier. The two methods share the same background moments.
[Training](fit_varying.py) used 1,110 combinations of baseline,
protein and fold. Refitting the two constraints together reproduced
the original 380 coefficient vectors byte for byte. The [228 smooth
fits](smooth_weights.tsv) include the following vectors trained on
all enzymes for use on other proteins.

| Baseline | Model | V | A | P | S |
| --- | --- | ---: | ---: | ---: | ---: |
| Urn | VA | 0.5646 | 0.1205 | 0 | 0 |
| Urn | VAP | 0.5146 | 0.1049 | 0.2399 | 0 |
| Urn | VAS | 0.5589 | 0.1193 | 0 | −0.0821 |
| Codon | VA | 0.5763 | 0.0352 | 0 | 0 |
| Codon | VAP | 0.5319 | 0.0279 | 0.2227 | 0 |
| Codon | VAS | 0.5746 | 0.0350 | 0 | −0.0442 |

Positive P here places a steeper decay on loosely packed sites. The
coefficient describes the fit on background pairs. Its usefulness
depends on the separate test predictions.

[Independent checks](check_varying.py) cover 20 problems with numerical
gradients and Hessians, 320 constrained solutions compared with SLSQP
and the first-order optimality conditions, empty support, conservation
of the mean slope and site totals, and perturbations of withheld
branches and genes. Repeating the earlier controls on ALDOA reproduced
156 archived count, score and profile values to tabulation precision.
After adding the smooth option the preceding ALDOA run retained the
same 46 estimate records, 300 background rows, eight band summaries
and repeated position controls.

## Results in the 35 additional mammalian proteins

**Allowing steeper decay at loosely packed sites did not consistently
improve either primary outcome.** The [35 reconstructions](validation/README.md)
contributed 142,013 non-sister pairs in 525 held-out clade blocks.
The whole-sequence coefficient was zero in 113 blocks for the urn
and 97 for codon, and at its upper bound in 211 and 238 respectively.
These are counts of folds, including many that share training data.

The primary common VAP, VA and VAS estimates had identical contrasts
for every gene under both baselines. In the smooth follow-up the
coefficient on packing was positive but the change in distance
contrast was very small. For the smooth VAP versus VA comparison,
all ten intervals for the change in the contrast across five panels
and both baselines included zero. On the additional 35 proteins,
positive entries below mean a smaller absolute log near/far contrast
or a higher log score per observed N. Brackets give paired gene
bootstrap intervals (95%, 10,000 draws).

| Comparison | Baseline | Contrast reduction | Count score change |
| --- | --- | ---: | ---: |
| Common VAP vs VA | Urn | 0 | 0 |
| Smooth VAP vs VA | Urn | −0.000057 [−0.000198, 0.000076] | 0.000012 [−0.000006, 0.000028] |
| Local VAP vs VA | Urn | 0.000127 [−0.000167, 0.000477] | 0.000022 [−0.000031, 0.000081] |
| Common VAP vs VA | Codon | 0 | 0 |
| Smooth VAP vs VA | Codon | −0.000115 [−0.000255, 0.000015] | 0.000012 [−0.000007, 0.000034] |
| Local VAP vs VA | Codon | 0.000144 [−0.000092, 0.000415] | 0.000010 [−0.000040, 0.000061] |

Removing HPRT1 because of numerical warnings gave smooth contrast
reductions of −0.000055 and −0.000125. Against smooth VAS on all
35 proteins the changes were −0.000068 and −0.000116 respectively.
In the tables, `common_` uses the shared L1 fit, `smooth_` the shared
Euclidean fit and `local_` a background-only L1 fit.

### Repeated contact and all-position controls

| Baseline | Raw | Contact | Matched global | Both | Both with shared limit | Duplicated global | All-position global |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Urn | 0.7496 | 0.7145 | 0.6451 | 0.6304 | 0.6449 | 0.6159 | 0.6198 |
| Codon | 1.1168 | 1.0891 | 1.0127 | 1.0062 | 1.0140 | 0.9969 | 0.9936 |

Each entry is a mean of within-gene absolute log ratios. The
exceptionally small raw N sums in CNOT9 make these means sensitive
to individual proteins. Contact alone reduced the contrast in 31/35
genes under the urn and 26/35 under codon. Adding contact to the
matched global model with separate limits reduced it by 0.01470
[0.00182, 0.02953] and 0.00649 [−0.00496, 0.01910]. With the same
limit on the sum of the slopes the gain was 0.00021 [−0.00471,
0.00500] and −0.00135 [−0.00789, 0.00527]. The count score still
increased by 0.00132 [0.00008, 0.00279] under the urn and 0.00101
[−0.00320, 0.00641] under codon.

The all-position direct VAP versus VA contrast reductions were
0.00301 [−0.00419, 0.01038] and 0.00349 [−0.00170, 0.00889],
with improvements in 19/35 genes for each baseline. The corresponding
count score gains were 0.00060 [−0.00010, 0.00137] and 0.00016
[−0.00119, 0.00147]. A direct increase in the precision of the
distance correction was not established.

### Predicting locations at fixed raw pair totals

| Baseline | VAP vs VA | VAP vs matched packing permutations |
| --- | ---: | ---: |
| Urn | 0.00902 [−0.00060, 0.01941] | 0.01564 [0.00681, 0.02729] |
| Codon | 0.01252 [−0.00179, 0.02836] | 0.01907 [0.00719, 0.03361] |

These are conditional allocation log gains per observed N. The real
positions outperformed 199 matched rearrangements on average.
The advantage over VA alone was smaller and its interval
included zero for both baselines. Rearranging packing can itself
worsen an estimate. The larger gains over VA in the
[first additional sample](../ancestral_composition/PLACEMENT.md)
should therefore be interpreted with caution.

[Individual predictions](varying_genes.tsv) · [Coefficients by gene](varying_strengths.tsv) ·
[Paired differences](varying_contrasts.tsv) · [Numerical sensitivity](varying_sensitivity.tsv) ·
[Location comparisons](varying_positions.tsv) · [Location effects](varying_position_effects.tsv) ·
[Location sensitivity](varying_position_sensitivity.tsv) · [Rank displacement](varying_displacements.tsv)

## Reproduction

Use the [four original studies](../ancestral_composition/SHRINKAGE.md#reproduction)
and [additional 35 proteins](validation/README.md#reproduction). The
scripts read the frozen weights and quality tables from this report.
The optional `--repeat` on an earlier panel also recomputes contact
and position controls for a separate diagnostic run. Omit it for the
combined evaluation below.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_varying.py"
python "$d/fit_varying.py" "$work/fits" "$work/varied-training"
python "$d/apply_varying.py" enzymes "$work/fits" "$work/varied-enzymes"
python "$d/apply_varying.py" taxa "$work/other-fits" "$work/varied-taxa"
python "$d/apply_varying.py" replication "$work/replica-fits" "$work/varied-replication"
python "$d/apply_varying.py" outside "$work/outside-fits" "$work/varied-outside"
python "$d/apply_varying.py" validation "$work/validation-fits" "$work/varied-validation"
python "$d/evaluate_varying.py" "$work" "$work/varied-summary"
```

The [application](apply_varying.py) preserves fold membership and
recalculates the unrounded N and S references. The [evaluation](evaluate_varying.py)
checks the original raw and global profiles, branch counts in all
bands, and the constraints for every fitted fold.
