# Can a contact effect be learned across proteins?

This follow-up changes both the geometry and how the magnitude of the
local effect is estimated. Use the [fixed 37-gene panel](../ancestral_enzymes/PROTOCOL.md)
and the same tenets of clade holdout. Keep the two development proteins
outside estimation of transferred coefficients. Use the existing real
fits and observed N and S counts. The earlier Cα analyses informed the
design. Results from these same genes are exploratory.

## Geometry

Start from the same single experimental chain and reference mapping
per gene. Verify the Cα coordinates against the recorded digest before
using the corresponding side chains. Use the selected altloc for each
atom. Exclude hydrogens, deuterium and the backbone N, Cα, C, O and OXT.
Use Cα as a proxy only for glycine. Exclude residues without usable
side-chain atoms. Require alignment separation greater than two for all
geometry comparisons. Record the digest of the new atom sets.

* A **side-chain contact** has a minimum distance at most 4.5 Å between
  the retained atoms. This is a fixed operational definition for the
  experiment. The reference Cα model uses 8 Å. Neither uses interfaces.
* For each focal position, match its K side-chain neighbors to K distinct
  noncontacts outside both cutoffs. Minimize total absolute mismatch in
  sequence separation, breaking ties by how well the neighbors' Cα
  contact degrees match. Use only reference coordinates to do this.
  Do not match on any observed substitutions or use the evaluated
  protein's scores for selection.
* Linear and randomized controls choose K residues from mapped sites.
  Linear takes the nearest nonadjacent positions by sequence index,
  breaking ties by site number. Randomized samples without replacement
  from noncontacts using seed 45286. Use a common position mask for
  all models. Retain all unscored positions at their original relative
  weight. There is a single background normalization per gene.

## Estimator

For each held-out pair p and site i let B be the earlier global sequence
decay estimate for the N second-moment urn, with the analogous codon model
as a secondary baseline. Reproduce their pair totals and global slopes.
Retain existing S expectations, clade definitions and all held-out pairs.

Compute mean parental amino-acid TV over each neighborhood using available
sites. Set the local predictor z to **matched noncontact TV minus side-chain
contact TV**. Positive values indicate a more conserved environment than
at matched noncontacts. Also evaluate global minus local TV using side
chains, Cα, linear, matched or randomized neighborhoods. The whole-sequence
mean leaves out i. Require common support across all maps and the existing
global comparator. Set z to zero if unavailable. Use

    E[p,i] = B[p,i] exp(γ z[p,i]) × sum(B) / sum(B exp(γ z))

where sums cover the full prespecified held-out panel of one gene.
The last constant preserves the pooled N expectation. It uses no observed
pair matches and cancels from the within-pair allocation and within-gene
near/far ratios. Apply the same constant when examining terminal pairs.

## Learning and assessment

Choose γ from 0, 1/8, 1/4, 1/2, 1, 2, 4. Use the smallest maximizer of
the mean per-gene log score for allocation of N matches among sites
within each pair, normalized per observed N match. The grid includes
zero as a genuine no-change option. Train on the other 36 proteins,
leaving the scored gene entirely out of the spatial coefficient fit.
Fit one value per baseline and map, with no optimization against the
distance profile. Use all pairs in the other proteins to choose γ for
both the all-pair and terminal evaluations. Include the fixed γ = 1
comparison and the full training curves to make shrinkage visible.

* Primary comparison is the matched side-chain contrast against the
  same global-only N second-moment baseline. Determine whether allocation
  and N count prediction improve together, and whether |log R| shrinks.
  Also check N/S odds and the controls above. Compare global-minus-side-chain
  against global-minus-matched, Cα, linear and random terms. Give each
  protein equal weight and report the number of undefined scores.
* Use 5,000 shared resamples of whole genes with replacement. Refit the
  discrete choice inside each resample, excluding every occurrence of
  each evaluated gene from its training data. Include ties and zero
  coefficients in each descriptive summary. Correlated species histories
  limit generalization of the intervals.
* Verify that a planted allocation effect can be recovered and that
  identical contexts give the unadjusted prediction. Verify mass
  preservation, branch holdout, absence of scored-gene training leakage
  and the presence of both expected and observed matching counts.
  No biological ground truth for R or adaptive sites is assumed.
