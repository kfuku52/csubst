# Does joint inference change the apparent value of contact correction?

[Decomposing the PGK result](../ancestral_coupling/CHANNELS.md) revealed a
large residual trend in S even when N was nearly flat. The pattern differed
between proteins and between the urn and codon model. One potential source
is dependence between two inferred changes, especially if they share an
uncertain parent. An [earlier count study](../omega_low_count_20261116/POSTERIOR.md)
examined this dependence. A [separate experiment](../omega_low_count_20261116/SHARED_EXPECTED.md)
examined conditioning in the codon predictions. Here the question concerns
the interaction with a contact-based correction. Treat this as a follow-up
on the same genes and fixed fits. The two development genes serve as
implementation controls.

## Three ways to treat the parent states

Keep the fitted tree, codon model, likelihoods, masks and rate classes
fixed. At every eligible pair-site compare

1. separate observed and separate predictive edge projections, as in the
   earlier [study](../ancestral_coupling/README.md)
2. joint observed matches with separate predictions, as in the existing
   CSUBST `--pair_posterior joint` codon option
3. joint observations and joint predictions under the same fitted model.

The last comparison is experimental. Retain joint per-site N counts so
the neighborhood effect can be fitted to the same estimand that is
scored. Do not substitute these conditional predictions for a known
generating model. The posterior still uses all tip observations.

## Joint predictive agreement

Let Z contain a rate category and the two parent states, with law given
the tips. For each edge, compute probabilities of changing to amino acid
k under its **raw** transition kernel. Call these uₖ(Z) and vₖ(Z) and
denote the sums over k by U and V. Average over Z once. Define

    B = sum_k E[uₖ vₖ]
    aₖ = E[uₖ V]       bₖ = E[U vₖ]
    H = sum_k min(aₖ, bₖ)

The two vectors a and b have equal mass E[U V]. They are unnormalized
destination distributions conditional on two N changes. The original
diagonal contribution for destination k cannot exceed either aₖ or bₖ.
Thus B ≤ H ≤ E[U V]. Conditional on a double event, H / E[U V] is the
maximum possible agreement given the two integrated destination marginals.
Mixing with this coupling preserves those two marginals and the total
double-event probability. It need not preserve every marginal conditional
on the individual latent configuration Z. This is distinct from applying
a maximum independently inside each ancestral state.

For S match the two derived codons, restricting each edge to changes within
a synonymous family. For observed N and S use transitions conditional on
the descendant data in place of the raw kernels. In both calculations
move descendant features back up the intervening paths with the conditional
transitions and average at the last common ancestor. Correct neither
channel for paths with multiple hits inside an edge.

## Checks and comparisons

* Enumerate all assignments on small trees with gaps, ambiguity, zero
  lengths, a polytomy and rate mixtures. Cross-check joint observations
  against the production pair posterior and separate observed and predicted
  counts against `search`. Cross-check joint predictions against the
  previous implementation of shared predictions. Check input masks and
  upper bounds explicitly.
* Reuse the predefined [enzyme panel](../ancestral_enzymes/PROTOCOL.md)
  and clade splits, scoring all eligible pairs and terminal pairs.
  Retain the same 8 Å neighborhoods, linear, shuffled and whole-sequence
  controls, matched masks and overlap of parental AA distributions.
  Keep observation and prediction choices fixed within comparisons of
  contact effects. There is no change to the CSUBST defaults.
* For each observation and prediction convention, estimate the
  [site-conditioned decay](../ancestral_neighborhood/README.md) and
  [bounded excess](../ancestral_coupling/PROTOCOL.md) on the background
  folds. The primary contrast for the former adds contacts to global
  context. For the latter compare contact against both constant and global
  agreement. Compare held-out count, site allocation and N/S odds scores.
  Report how the signed N, S and ωC distance contrasts change. In a
  sensitivity analysis exclude sister pairs from scoring and recompute
  quartiles, leaving the fitted predictions untouched. Use 10,000 common
  paired gene draws, reporting support and zeros. These diagnostics do
  not assign an optimal distance profile to empirical ωC.
