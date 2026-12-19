# Simultaneous transfer across protein identities and taxa

The prior [nonmammalian test](../../ancestral_taxa/PROTOCOL.md)
reuses the enzyme genes, with each corresponding mammalian gene excluded
from training. The [additional 30 proteins](../PROTOCOL.md) still use
mammalian taxa. Here require both different genes from the original 37
and no mammalian sequences in the analysis. Record this design after
fixing the all-site coefficients at c7ee749 but before selecting these
nonmammalian taxa or examining the additional panel's results.

* Start with the 30 proteins with experimental structures from the
  [locked selection](../manifest.tsv). Apply the same 38-species
  complement, 95% coverage, 75% identity, codon and stop rules as in
  the original nonmammalian test. Keep every gene with at least 20
  retained nonmammalian species. Verify human transcript matches and
  the original mammalian input hashes. Carry over the human structural
  coordinates and alignment columns. Trace all inclusions and exclusions.
  Neither the human sequence nor any other mammal may occur in a fit.
* Fit ECMK07+F+R4 and the ordinary urn and codon estimators using the
  same fixed topology protocol and options. Use seed 447101 plus the
  zero-based index among the original 96 candidates. Check underflow,
  masks, input identities, sister exclusion and clade partitions. If
  warnings occur include a sensitivity check dropping flagged genes.
* The primary contrast is the change in absolute log near/far ωC from
  adding P to VA using the [direct all-site model](../../ancestral_composition/ALL_SITES.md)
  under the ordinary empirical_all urn. Evaluate codon, predictions
  obtained by tilting individual sites and the permutation VAS in
  parallel. Also examine all four bands, the conditional N/S odds,
  expected N totals and site predictions. Reconstruct the original
  contact, global and joint decay with the common bound control and
  compare the direct effects on the matched set of sites. Use fixed
  coefficients from the 37 enzymes. Do not fit new cross-gene weights.
  Refit the within-protein decay on the nonmammalian background alone.
* Use equal gene weights and the same paired draws of genes (10,000
  bootstrap replicates and seed 91183). Do not filter on any resulting
  quantity. Report sample size and undefined contrasts. Results for
  the same protein in different taxon panels share the structure,
  alignment and gene properties. The projection to nonmammals can
  be less reliable away from the human reference. No extrapolation
  to a random proteome or assertion of independent species sampling
  is intended.
