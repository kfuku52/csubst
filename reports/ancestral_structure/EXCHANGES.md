# Learning partner preferences from exchanges of four branches

The [branch-margin experiment](MARGINS.md) substantially reduced
the effect of the original contact adjustment on 37 enzymes and
30 other mammalian proteins. Those proposals were fitted without
taking the constraint into account. Test whether an estimator
trained on exchanges of partners can retain a structural contribution
and improve prediction with the same margins. This is exploratory.
The first four panels, some individual proteins in the fifth panel
and earlier simulation experiments are known. Record the approach
before calculating the exchange statistics.

## Conditional objective

In one of the same focal blocks consider four distinct branches.
Compare any two different pairings for which all four required edges
are present and have positive raw expectations. Count the comparison
once, with no arbitrary preference for ordering. For example, for
ab,cd against ac,bd define

    R = B_ab B_cd / (B_ac B_bd)
    y₁ = y_ab y_cd,  y₂ = y_ac y_bd
    x = z_ab + z_cd − z_ac − z_bd
    p = logistic(log R + x · β)
    L = y₁ log p + y₂ log(1 − p) .

B and y are raw expected and observed N counts. Each column of z is
a log ratio of proposed to reference N expectation. Any multiplicative
factor specific to an individual branch cancels from R and any additive
branch effect cancels from x. The products weight the two alternatives.
They are a composite prediction score for fractional counts, with
overlapping exchanges, branches and posterior information. They do
not count independent events or yield a likelihood-ratio test.

* G uses whole-sequence decay, C the 8 Å contact estimate, L the
  nearest linear sequence neighbors, and R a random set of neighbors.
  Each uses its own original training-clade decay estimate relative
  to raw on the same cell support. R here names the random predictor
  when used as a model suffix. The formulas above use the raw odds.
* As a second comparison, use the frozen matched direct predictions
  VA, VAP, VAS from the [margin study](MARGINS.md), each relative to
  the proposal from G. These retain the same deletion of a gene when
  training the direct predictors.
* Fit C and G separately. Combine G with C, L or R. Also combine G
  with VA, VAP or VAS. Include a duplicate G as a negative control.
  Keep the predictors, training subsets and fits separate by baseline.
  The main comparison is GC versus G. Compare GC against GL and GR to
  determine whether spatial position matters. In the second comparison
  test G with VAP against G with VA and G with VAS.

## Fitting and prediction

Take one constrained Newton step at β = 0. Within each protein sum
the gradients and negative Hessians of L and divide by the sum of
y₁ + y₂ over all its eligible exchanges. Average over training genes
with positive exchange mass. Maximize

    U · β − ½ βᵀ H β − 0.00005 (Σ β)²

with nonnegative coefficients and a common limit of four on the
sum. Penalizing the sum makes an exact duplicate no cheaper. The
limit permits amplifying the small partner-dependent terms left
after balancing. Also report a conservative limit of one and the
weight assigned to each component. Use the 37 enzymes for training.
Omit all exchanges of the corresponding gene when scoring an enzyme
or its nonmammalian counterpart. The direct predictor weights used
to construct training features are themselves leave-one-gene-out.
Their earlier fits can include the focal enzyme when computing a
different enzyme's features. Thus the enzyme results for these
secondary predictors are development diagnostics.

Predict A = B exp(z · β) on every focal block, retaining zero cells.
Apply the [branch projection](branch_margins.py) to A at raw B margins.
Verify its exchange odds and the totals. Report the retained effects
of fitted partner preference separately from the larger shifts that
can occur when adjusting branch totals. The method never fits to
the distance labels. Test the enumeration against direct four-branch
loops, finite differences of L, the constrained solution against an
independent optimizer, invariance to branch multipliers, null and
zero-support cases, and omissions in training.

## Evaluation

Use the five empirical panels. On the 35 additional mammalian genes
look for improvements of GC versus G in both mean absolute log
near/far contrast and N count prediction for the empirical_all urn.
Check the codon model, both neighbor controls, the four-band profile,
N/S prediction and the normalized exchange score. Include the
uncorrected and unit-slope branch-balanced references. Use the same
protein resampling, numerical-flag exclusions and raw-count floor of
one as in the margin study. An improvement in exchange score alone
does not establish improved ωC.

Use the [same paired reconstructions](../ancestral_pair_traits/REFITS.md)
with both rate fits and all four arms. Rebuild the extra neighbor
proposals from matching fit intermediates or exact replays, validating
the original counts and global predictions. Compare the frozen
37-enzyme fits with raw and with one another using the same seed
resampling, inferred and true distance bands, known targets and
paired shifts as the margin replay. Give particular attention to
the relative effects in the rates and contact arms. Require evidence
of specificity and preservation of the signal before recommending
an adjustment. No change to CSUBST defaults is planned.

## Implementation and training checks

[Training](fit_exchange.py) found 10,337,529 eligible exchanges per
baseline on the 37 enzymes. These are overlapping combinations,
with substantial differences in observed mass among genes.
[All 1,368 fitted vectors](exchange_weights.tsv) reproduced exactly
after serialization, including omissions. For each one- or two-variable
quadratic, [the solver](exchanges.py) compares the interior stationary
point to the optimum on each edge of the feasible set. It checks
the first-order optimality gap after fitting. Duplicate G gave
the same effective coefficient as G. In the following table each
two-predictor entry gives the two individual weights in order at
the primary limit of four.

| Predictors | Urn | Codon |
| --- | ---: | ---: |
| C | 1.9925 | 2.4837 |
| G | 2.3327 | 2.4908 |
| GC | 2.3327, 0 | 2.4908, 0 |
| GL | 2.0729, 0.6210 | 2.4908, 0 |
| GR | 2.3327, 0 | 2.4908, 0 |
| G and VA | 1.4394, 1.1492 | 2.4908, 0 |
| G and VAP | 1.3657, 1.1242 | 2.4908, 0 |
| G and VAS | 1.4023, 1.1946 | 2.4908, 0 |

The GC fit put zero weight on C in each of the 37 gene deletions
under both baselines. It cannot improve the held-out estimates over
G at this limit. This finding concerns the measured predictor with
this score. It does not imply absence of physical interactions.

[Numerical checks](check_exchanges.py) compare the pair-based
enumeration with direct enumeration over four vertices on 33 graphs,
the gradient and Hessian with finite differences on 16 problems and
160 constrained optimizations with SLSQP. They also verify invariance
to multipliers on individual branches, the recovered exchange odds,
zero mass, missing edges and leave-one-gene-out fits.

## Empirical predictions

The [predictions](exchange_genes.tsv) cover 428,637 pairs and
31,111,076 overlapping exchanges per baseline. The maximum relative
error in any preserved branch total was below 2 × 10⁻¹³. The raw
and unit-slope controls reproduced the [branch-margin comparison](MARGINS.md).
On all five panels, GC and G had the same effects at both limits.
The table shows the decrease in absolute log contrast and the
change in N log score per observed N relative to raw. The fitted
G slope alone was allowed to reach four. Positive values favor G.

| Panel | Urn contrast | Urn N score | Codon contrast | Codon N score |
| --- | ---: | ---: | ---: | ---: |
| 37 training enzymes, gene omitted | 0.01554 | 0.001340 | 0.01512 | 0.001228 |
| 30 other mammalian proteins | 0.01936 | −0.000173 | 0.02668 | −0.000303 |
| 35 additional mammalian proteins | 0.01651 | −0.000649 | 0.02079 | −0.000477 |
| 17 nonmammalian enzymes | 0.08681 | 0.004046 | 0.09034 | 0.003953 |
| 8 other nonmammalian proteins | 0.14522 | 0.021737 | 0.16453 | 0.032803 |

On the 35 additional mammalian proteins the [paired 95% intervals](exchange_effects.tsv)
under the urn were [0.00911, 0.02520] for the contrast and
[−0.001812, 0.000327] for the N score. Only 16/35 N scores improved.
The corresponding exchange score change was −0.000468
[−0.001225, 0.000284]. Using C alone reduced the contrast by
0.00328 [0.00184, 0.00493] with a change of 0.000195
[−0.000169, 0.000539] in N score. Thus a smaller contrast does
not reliably indicate better prediction on these proteins.

Adding VAP instead of VA to G reduced the contrast by 0.000697
[−0.000534, 0.001969] under the urn. Its N score change was
−0.000057 [−0.000181, 0.000071] and its exchange score change
was −0.000207 [−0.000335, −0.000084]. The latter remained negative
after excluding the flagged fit and after requiring a minimum of
one in every raw band count. Under codon the primary direct variants
all reduced to G. None of these comparisons supports a general
structure-specific correction.

## Recovery of known contrasts

The 256 [paired fits](../ancestral_pair_traits/REFITS.md) gave 21,504
profiles across predictors, baselines and distance orderings. Each
branch total was preserved to relative error below 2 × 10⁻¹³. The raw
and unit G controls reproduced all 128 means and 64 shift rows from
the [margin analysis](MARGINS.md). Every one of the 672 paired GC
versus G comparisons at the two limits had exactly zero difference.
The training step had assigned zero weight to C.

The table gives the decrease in absolute error of the log near/far
contrast relative to raw at limit four. These comparisons use
inferred quartiles and four fitted rates, with 95% intervals from
5,000 joint resamples of 16 seeds on each scaffold.

| Scaffold | Estimator | Rate variation | Contact variation |
| --- | --- | ---: | ---: |
| PEPC | Urn | −0.04166 [−0.11819, 0.02384] | 0.10854 [0.00161, 0.20988] |
| PEPC | Codon | −0.04396 [−0.13506, 0.03081] | 0.10775 [0.00262, 0.20677] |
| PGK | Urn | −0.01896 [−0.14366, 0.09655] | 0.08726 [−0.09432, 0.26778] |
| PGK | Codon | −0.01609 [−0.12199, 0.08521] | 0.10856 [−0.07703, 0.29369] |

The apparent improvements on the PEPC contact arm came entirely
from G. With generating distances, all eight intervals included
zero. In the paired signal-minus-drift contrast PEPC had a target
shift of 0.350 and the fitted G gave 0.487 for urn and 0.500 for
codon. For PGK the target was 0.312 and the estimates were 0.158
and 0.212. Limiting G to one instead gave 0.210 and 0.200 for PEPC
and 0.076 and 0.096 for PGK. Preserving branch totals alone leaves
room for both overestimation and attenuation of a real change.

[Mean errors](exchange_recovery_means.tsv) ·
[Paired comparisons](exchange_recovery_effects.tsv) ·
[Signal recovery](exchange_recovery_shifts.tsv) ·
[Nonzero contact coefficients](EXCHANGE_SCALE.md#check-on-known-contrasts)

## Reproduction

Start with the [five fitted panels and margin inputs](MARGINS.md#reproduction)
and the [paired rate-model fits](../ancestral_pair_traits/REFITS.md#reproduction).
Use the same macOS arm64 software environment documented for those
analyses. The [neighborhood calculations](exchange_inputs.py) rebuild
the original clade splits, global and contact estimates, and add the
linear and random controls. The fitted vectors in this directory
are used by the [evaluator](evaluate_exchange.py).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_exchanges.py"
python "$d/check_exact_exchange.py"
for pair in enzymes/fits taxa/other-fits replication/replica-fits outside/outside-fits validation/validation-fits
do
    sample=${pair%/*}
    python "$d/exchange_inputs.py" empirical "$sample" "$work/${pair#*/}" \
        "$work/margin-$sample" "$work/exchange-$sample"
done
python "$d/fit_exchange.py" "$work" "$work/exchange-score"
cmp "$d/exchange_weights.tsv" "$work/exchange-score/exchange_weights.tsv"
python "$d/exact_exchange.py" "$work" "$work/exact_exchange.tsv"
python "$d/evaluate_exchange.py" empirical "$work" "$work/exchange-summary"
python "$d/exchange_inputs.py" simulated "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" \
    "$work/paired" "$work/switch-replays" --jobs 2
python "$d/evaluate_exchange.py" simulated "$work/paired" "$work/switch-replays" \
    --out "$work/exchange-recovery"
```

The commands above re-run the reconstructions. If saved fit
intermediates are available, `--cache` can reuse them after checking
alignments, models, projected counts, branch identifiers, generating
targets and global expectations. The [training audit](exchange_training.tsv)
gives the number of supported exchanges, total product weight and
per-gene first and diagonal second-order statistics.

## Sensitivity to the quadratic approximation

The zero weight on C could result from taking just one step. Before
examining the full objective, specify a check on the same training
exchanges at both limits. Maximize the exact penalized score along
G, then evaluate the directional derivative for adding C or replacing
some of G with C at the upper limit. Concavity makes a nonpositive
maximum feasible derivative sufficient for global optimality. If a
positive direction remains, fit the two predictors jointly. Repeat
after deleting each protein. Compare the derivatives at zero with
the archived sufficient statistics and check against small examples.

The [exact solver](exact_exchange.py) reproduced the gradients and
diagonal curvatures at zero for each protein. It profiles out G at
each C by finding the root of the decreasing G derivative or the
appropriate endpoint. It then solves the remaining one-dimensional
problem with the same boundary check. [Independent examples](check_exact_exchange.py)
verified 80 finite-difference gradients and 160 constrained fits,
including instances whose optima put weight on C.

At limit four, exact G rose from 2.3327 to 2.4324 for the urn and
from 2.4908 to 2.6056 for codon. All [152 solutions](exact_exchange.tsv)
across the two limits, two references and 38 gene selections still had
C = 0. The least negative feasible C derivative was −0.00004147.
The largest linear optimality gap was below 9 × 10⁻¹⁹. The zero
estimate is therefore robust to the quadratic approximation at the
specified penalties and scale.

In the [scale sensitivity analysis](EXCHANGE_SCALE.md), equalizing
curvature or removing the penalty often gave C positive weight,
with no reproducible decrease in the held-out distance contrast.
