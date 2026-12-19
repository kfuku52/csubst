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
