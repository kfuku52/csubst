# Finite observations on the background branches

The adaptive strengths in the [conditional comparison](ADAPTIVE.md) can
use the exact expected number of N matches on all background pairs.
With the 17 nonmammalian families the fitted pair strength u frequently
reached one of its endpoints. Measure the effect of replacing the
background expectation by actual N matches. Specify the comparison before
running it.

## Design

Use the same ancestral draws, assignments, true rates, pairs, exclusions
and frozen models as in the [known-rate experiment](ORACLE.md).
Draw each terminal endpoint **once per branch and site** under the true
independent law. Reuse the endpoint for all pairs involving that branch,
including pairs sharing a parent. Preserve the dependence between pairs.
Count a match when both endpoints differ in amino acid from their
respective parents and have the same derived amino acid. Verify counts
against the earlier independent generator on terminal focal pairs but
use focal **expectations** for evaluation to isolate background noise.

* Fit all three coefficients (global decay, t and u) to the sampled
  background. Retain the fixed, global, joint and split comparisons
  for both rate assignments. Use a zero shift for uninformative data.
  Compare exactly the same sample of 64 draws per protein to the
  conditional run. The other settings remain unchanged.
* Isolate shrinkage error with a control that fixes only the global
  slope to the one estimated with the exact background. This isolates
  sampling in t and u. In both conditions keep the true site effects
  of terminal codon changes unspecified, partially specified or exact
  in the same way as before.
* Record the number of background matches, use of boundary weights
  and changes in expected N count and allocation score and absolute
  log near/far error. Bootstrap whole simulations in pairs with 5,000
  draws and seed 71413. A higher score against the estimated global
  fit can reflect deterioration of that reference. For direct
  comparison report absolute error against the conditional truth and
  expected log losses (Poisson divergence per expected N) for pair
  totals and site-by-pair cells relative to the truth.
* Use PEPC and PGK as two distinct amounts of information. This
  experiment isolates one kind of noise while conditioning on correct
  ancestral states and S counts. It does not simulate the error in
  fitting a phylogeny or inferring ancestral posteriors.
