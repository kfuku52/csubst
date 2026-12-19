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
