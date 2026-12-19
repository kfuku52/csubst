# What if the original prediction already knows the site rates?

The [frozen site weights](README.md) put more expected N at variable
sites. Test whether this helps only when some rate variation is missing.
We can compute the complete conditional distribution of an N match
at terminal sites given the ancestral codons. Define this check before
running it. It measures the conditional error of a statistical estimator.

## Design

Use the PEPC and PGK scaffolds and N rate classes of the [paired
experiment](../ancestral_transfer/PROTOCOL.md) and new seeds
710001–710064 and 720001–720064. Use the same focal tips and background
tips but exclude sister pairs from training and testing. Condition on
one draw of parental codons per replicate. Integrate terminal outcomes
with the codon transition matrices. Use the true parent distances to
form four equal-frequency bands within each protein. No ancestral
reconstruction or terminal sampling error enters this calculation.

Use two assignments of rate classes. In the original, class ranks
come from surface area on PEPC and negative contact number on PGK. In
the control, move each site's entire column of states together with
its class by a random permutation of structurally eligible sites.
This breaks the relation of rates to spatial packing while preserving
each pair's true total, the list of rate classes and the association
of the site's own divergence with its rate. Leave the other columns
untouched. Use RNG seed 900000 plus the draw number including the protein
prefix for this permutation.

For a site with true N multiplier m, compute the reference N expectation
given the parent codons using multipliers 1, √m or m. These represent
omitted, partially specified or correct rates. At the correct rates the
unmodified model must recover every pair-site mean. Give the S channel
its correct conditional mean throughout. On the background pairs fit
the usual global decay to the conditional N means. It must be zero or
predict identically at the true rates. Transfer the frozen codon
coefficients without fitting them on these proteins. Use the same
normalization over the single set of focal pairs. Compare the primary
VA, VAP and VAS and the wider and nonlinear VA and VAP with global
decay alone. VAPZ and the fixed mirrored contrast are secondary.

## Outcomes

The target ωC is one under conditional independence. Keep the S means
fixed and score the truth at each site and pair under each prediction.
Use changes in the expected log score of the pair totals and site
allocations per N match and absolute error in the near/far log contrast.
Use centered RMS on all four distance bands too. All changes relative
to an exact prediction must be nonpositive apart from rounding.
Check the joint loss directly against the full site-by-pair prediction.
Since all tilts preserve the sum of focal expected N, pooled ωC cannot
improve in this experiment. Compare both assignments of the same
replicate using 5,000 paired draws per scaffold, seed 71413. Report
separately what the full adjustment buys and what adding P buys.
These are controlled conditional codon calculations. They do not
simulate the empirical_all urn estimator or its reconstruction errors.
