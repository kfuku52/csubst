# Can structure identify which other branch will match?

The [direct adjustments](../ancestral_pair_traits/README.md) preserve
the total predicted N matches over each focal set. A branch appearing
in many pairs can gain or lose expected matches with all its partners.
The change in a near/far contrast could reflect which branches occur
in each band. Test a more restrictive normalization that preserves
the reference total for **each individual branch**. This is an
exploratory follow-up. The first four empirical panels and earlier
simulations have already been examined. The next 35 proteins are
being reconstructed, with the first results from individual genes
available. Specify the normalization and comparisons before trying it.

## Estimator

Within one focal set write B for the reference vector and A for a
positive tilt of it, both indexed by unordered pairs p. The matrix M
has one column per pair with a one at each incident branch, and zeros
elsewhere. Preserve zero cells and minimize the sum of

    E_p log(E_p / A_p) − E_p + A_p        subject to M E = M B .

This includes within-clade and between-clade focal sets. There is no
diagonal or implicit pair outside the observed set. On the positive
support, B is feasible and the objective is strictly convex. Its
solution has E_ab = A_ab exp(u_a + u_b). The multipliers need not be
unique, for example on a bipartite graph. A tilt that separates
entirely into two individual branch multipliers cancels. With no
freedom left, including a single pair, E equals B. Neither the
observed counts on the focal set nor the distance labels enter this
operation. Adjust only N expectations. Every fold total is preserved
since every pair contributes to two branch sums.

Check zero support, disconnected graphs, bipartite and non-bipartite
graphs, row order, additive log tilts and the margin equations. Check
the optimum independently using small problems with known solutions
and the first-order conditions in the null space of M. Record the
largest relative error on positive margins. Do not drop sparse cases
or silently return an unconstrained fit.

## Evaluation

* Use the same clade blocks, unrounded observations, sister exclusion,
  and **matched** coverage and coefficients as the original direct
  [pair study](../ancestral_pair_traits/PROTOCOL.md), including its
  omissions of training genes. Repeat on all five empirical panels.
  Fit the original contact and whole-sequence decay on the background.
  With raw B, balance the contact and global estimates separately.
  Include each unscaled estimate and each estimate rescaled to the
  same fold total as B. This separates a change in the overall level
  from redistribution among branches. With global B, balance VA, VAP
  and VAS. Contrast their results to the original direct adjustments.
  Also balance the three direct predictions back to raw margins to
  test the combined change. These operations use frozen proposals,
  without retraining them on the desired distance trend.
* The main comparison is balanced VAP versus balanced VA at global
  margins on the 35 additional genes under the empirical_all urn.
  Look for a reduction of absolute log near/far contrast together
  with a positive N count score change. Check the codon baseline,
  VAS, the unbalanced methods and the other four panels. Include
  N/S scores, centered four-band dispersion, and the fraction of
  the proposed change retained in the predicted counts. Repeat
  without numerical warning cases. Use 10,000 paired resamples
  of genes, seed 91183, on the same finite support per contrast.
  Retain undefined comparisons. Keep the panels separate.
* On the [paired rate-model fits](../ancestral_pair_traits/REFITS.md)
  the saved inputs include the matched global and direct estimates
  for each pair. Apply the same normalization at global and raw
  margins. Check the two scaffolds separately for rates, contact,
  drift and signal. Use the same generating targets, focal sets,
  seed resampling and fitted versus true distance labels as the
  [replay](RECOVERY.md). Check false trends and recovery of the
  genuine signal. Preserving marginal expectations cannot guarantee
  preserving a specific pair contrast.

## Location within a branch pair

Separately, apply the [fixed-pair allocation](../ancestral_composition/FOCAL.md)
to the same empirical splits, with the all-position VA, VAP and
VAS coefficients. This leaves every raw ωC unchanged. Verify the
overall gains against the [position study](../ancestral_composition/PLACEMENT.md).
Evaluate each distance band, the near-minus-far change in the VAP
advantage, and the sensitivity to requiring all four raw count sums
to be at least one in each band. Use the same paired gene resampling.
An allocation gain alone cannot validate a correction to ωC.

## Calculation

[Branch balancing](branch_margins.py) uses symmetric proportional
updates and a Newton step. For current branch sums c = M E and
target t = M B, the update solves

    diag(1/c) M diag(E) Mᵀ Δ = diag(1/c) M (B − E) .

Each column of the incidence matrix has two ones. The diagonal of
the matrix on the left is one and the off-diagonal entries are
E_ab / c_a. Use a least-norm step on singular graphs and backtrack
on the maximum absolute log ratio of branch sums. Positive edges
alone enter the system. The convergence criterion is a maximum
relative margin error below 2 × 10⁻¹³. In an initial RPE calculation
the Newton step for log margins failed on a nearly disconnected
weighted graph. Subtracting the edge expectations before summation
and solving for the count residual gave a maximum relative error of
2.23 × 10⁻¹⁶ or less in seven steps on that fold.

For the change retained, first rescale A to the total of B in each
fold, giving A′. Then D(B ∥ A′) = D(B ∥ E) + D(E ∥ A′), with D the
same divergence as above. The identity follows by summing
(B − E) log(E / A′) over edges and collecting equal branch totals.
The [calculation](branch_margins.py) checks this identity and stores
all three terms, summed over the folds. Use D(B ∥ E) / D(B ∥ A′)
only if the denominator is positive. This is a fraction of the
proposed change in the expected counts, independent of the change
in the distance contrast.

## Empirical results

Preserving the expected total on each branch left little of the
contact-related reduction in the near/far contrast in mammals.
The table gives the decrease in mean absolute log contrast relative
to unadjusted counts for the empirical_all urn. All estimates use
identical branches and observations within each panel.

| Panel | Contact | Contact, fold total fixed | Contact, branch totals fixed | Global, branch totals fixed |
| --- | ---: | ---: | ---: | ---: |
| 37 mammalian enzymes | 0.03039 | 0.01834 | 0.00121 | 0.00648 |
| 30 other mammalian proteins | 0.03411 | 0.01865 | 0.00148 | 0.00816 |
| 35 additional mammalian proteins | 0.03511 | 0.02468 | 0.00161 | 0.00676 |
| 17 nonmammalian enzymes | 0.09721 | 0.06504 | 0.01887 | 0.04257 |
| 8 other nonmammalian proteins | 0.06933 | 0.05345 | 0.02957 | 0.06538 |

For the 35 additional mammalian genes the residual effect of contacts
on the contrast was small but consistent. It was positive in 30 genes
for the urn, with a mean of 0.00161 [0.00091, 0.00242], and in 25
genes for codon, with a mean of 0.00176 [0.00088, 0.00277]. The
corresponding count gains were 0.00012 [−0.00005, 0.00029] and
0.00018 [0.00007, 0.00030]. Relative to the proposal rescaled to
the raw fold total, balancing retained a median 8.19% of the contact
divergence for the urn (34 positive denominators) and 7.88% for
codon (33). Some of the signal removed by the constraint could be
biological. This diagnostic identifies a dependence on the changing
totals without assigning a cause.

**Adding packing at fixed global margins did not improve both
primary outcomes.** Positive values favor VAP over VA. Intervals
are paired 95% gene bootstrap intervals.

| Additional 35 genes | Contrast reduction | Count score change per N |
| --- | ---: | ---: |
| Urn | 0.000627 [−0.000446, 0.001765] | −0.000079 [−0.000192, 0.000036] |
| Codon | 0.000607 [0.000118, 0.001147] | −0.000032 [−0.000130, 0.000074] |

With HPRT1 excluded, the contrast reductions were 0.000533 and
0.000653. With the count floor of one they were 0.000161 (26 genes)
and 0.000647 (31 genes). Real packing also gave no clear improvement
in counts over VAS, with changes of −0.000090 and −0.000035.
The [numerical audit](margin_audit.tsv) covers 30,480 constrained
predictions over focal blocks, baselines and models, including those
with no proposed change. The largest relative margin residual was
below 2 × 10⁻¹³ and the maximum number of iterations was 13.

At **fixed raw pair totals** the increase in the location score
from VAP over VA was 0.01205 in the nearest and 0.00114 in the farthest
quartile for the urn. Their paired difference was 0.01091 [−0.00412,
0.02717]. For codon the gains were 0.01634 and 0.00294, with a
difference of 0.01340 [−0.00328, 0.03117]. In the earlier 30 genes
the differences were −0.00547 and −0.00255. These samples do not
support a consistent distance dependence of the allocation gain.

[Per-gene results](margin_genes.tsv) · [Conditional location scores](margin_sites.tsv) ·
[All effects and sensitivity subsets](margin_effects.tsv) · [Learning from four branches](EXCHANGES.md)

## Reproduction

Use the same software, five sets of fitted inputs, and summary
tables as in [the slope experiment](VALIDATION.md#reproduction).
The [input reconstruction](margin_inputs.py) repeats both original
decay fits and the three direct adjustments on their matched cells.
The [evaluation](evaluate_margins.py) compares the controls available
in the earlier reports, including the unrestricted raw allocation
gains. No site allocation is inferred from a branch total.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_margins.py"
python "$d/margin_inputs.py" enzymes "$work/fits" "$work/margin-enzymes"
python "$d/margin_inputs.py" taxa "$work/other-fits" "$work/margin-taxa"
python "$d/margin_inputs.py" replication "$work/replica-fits" "$work/margin-replication"
python "$d/margin_inputs.py" outside "$work/outside-fits" "$work/margin-outside"
python "$d/margin_inputs.py" validation "$work/validation-fits" "$work/margin-validation"
python "$d/evaluate_margins.py" "$work" "$work/margin-summary"
```

The [independent checks](check_margins.py) cover 100 four-edge
cycles with a scalar root, 300 graphs with a known optimum and their
permutations, and a complete four-branch example with positive edges
spanning 17 orders of magnitude. They also check invariance across
folds, branch-specific multipliers, the optimality conditions in
the null space, tiny and zero mass, and invalid inputs.

In the tables `raw`, `contact`, `global`, `VA`, `VAP`, and `VAS`
are the original per-pair proposals. The last three use the global
reference. Prefix `fold_` rescales each proposal to the unadjusted
fold sum. Prefixes `raw_` and `global_` preserve every individual
branch total under that reference. For example, `global_VAP` and
`global_VA` have exactly the same branch margins as `global`.

For recovery use both input folders from the
[paired simulation](../ancestral_pair_traits/REFITS.md#reproduction).
The [replay](margin_recovery.py) checks the original scores including
both distance assignments, contact-independent reference levels,
focal tip identity between the drift and signal arms and common
arrays with the earlier single-rate output. It records the changes
in the count score only, since the margin constraint concerns pair
totals. The comparisons use the [same paired resampling](../ancestral_composition/evaluate_shrink_refits.py).

```sh
python reports/ancestral_structure/margin_recovery.py "$work/paired" "$work/sites-main" \
    --out "$work/margin-recovery"
```

### Recovery with known targets

The 256 fitted inputs gave 16,384 profiles. The largest branch
margin error was below 1.89 × 10⁻¹³. A common multiplier over the
single focal fold preserved near/far contrasts. Retaining the
individual branch margins generally changed the contrasts.
In the table, each entry is the reduction in absolute log near/far
error on adding P to VA for the +R4 urn with inferred distances.
The original VAP and VA use the contact-matched global fit.

| Scaffold | Arm | Original | Global margins | Raw margins |
| --- | --- | ---: | ---: | ---: |
| PEPC | Rates | −0.00553 | −0.00642 | −0.00655 |
| PEPC | Contact | 0.01237 | 0.00948 | 0.01382 |
| PGK | Rates | 0.00006 | 0.00008 | 0.00220 |
| PGK | Contact | 0.00829 | 0.00501 | 0.00512 |

The PEPC contact comparison with raw margins gave an interval
of [0.00058, 0.02614]. With generating distances it gave 0.00520
[−0.00963, 0.01944]. The codon and PGK intervals for this comparison
included zero under both distance orders. At raw margins the PGK
contact N score declined by 0.00204 [0.00050, 0.00356] per observed N
under the urn and by 0.00241 [0.00073, 0.00420] under codon.

Preserving the raw margins reduced recovery of the background shift.
With inferred distances, the PEPC target was 0.350. Matched global
decay recovered 0.284 for the urn, and enforcing raw margins lowered
this to 0.210. Direct VAP with raw margins yielded 0.222. With
global margins it gave 0.291, close to 0.291 for VA. In PGK the
same five estimates were 0.116, 0.076, 0.078, 0.118 and 0.117
against a target of 0.312. Branch-specific changes can therefore
carry part of the information about the background. This is a
reason to treat the constraint as a diagnostic.

[Mean errors](margin_recovery_means.tsv) · [Paired differences](margin_recovery_effects.tsv) ·
[Signal shifts](margin_recovery_shifts.tsv). The files have the
prefix `margin_recovery_` here. [Partner exchange](EXCHANGES.md)
adds the contact and other neighborhood controls to this check.
