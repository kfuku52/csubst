# Replicating the distance and site comparisons in different proteins

The [37 mammalian enzymes](../ancestral_enzymes/README.md) informed our
choice of predictors. The [nonmammalian study](../ancestral_taxa/PROTOCOL.md)
uses separate tips from some of those same proteins. Here the test uses
other proteins. Register selection, comparisons and coefficients before
selecting the new panel. No ωC statistic or number of observed matches
will be used to select a gene.

## Selection

* Use [UniProtKB](https://rest.uniprot.org/uniprotkb/search?query=%28organism_id%3A9606%29%20AND%20%28reviewed%3Atrue%29%20AND%20%28length%3A%5B200%20TO%20500%5D%29%20AND%20%28database%3Apdb%29)
  reviewed human sequences of length 200–500 with a PDB cross-reference.
  Require a unique primary gene symbol consisting of ASCII letters, digits
  or hyphens and a unique sequence of standard amino acids. Exclude the
  48 initial enzyme genes and accessions and PGK1 and PGK2. Use the
  accession and sequence digests to lock the new sample.
* Order the remaining accessions by SHA256 of the UTF-8 string
  `csubst-structure-1/` followed by the accession. Using the
  [same UCSC source and filters](../ancestral_enzymes/PROTOCOL.md),
  require an exact human protein match and at least 35 mammalian taxa.
  Keep the first 96 passing sequences in this order with less than 40%
  identity to every member of the original 48 and every earlier retained
  candidate. Define identity here as identical amino acids divided by
  the shorter protein length after global alignment using the same
  scores as the previous structure mapping. This only limits redundancy.
  Divergent homologs and shared biological roles can remain.
* Consider X-ray structures only. Apply the same PDBe SIFTS resolution,
  coverage and human chain criteria and validate Cα coordinates as for
  the 37 enzymes. Retain **every** qualifying candidate. Record failures.
  Use the same ECMK07+F+R4 and both CSUBST searches with fixed topology
  and seed 347101 plus the zero-based candidate index. Check warnings,
  count agreement, tree distances and sparse support. Evaluate sensitivity
  to excluding problematic ancestral state tables. This panel favors
  soluble, alignable, structurally characterized proteins.

## Frozen analyses

Use the unrounded counts and clade holdouts from the [taxon experiment](../ancestral_taxa/PROTOCOL.md).
Use sister-excluded pairs for fitting and scoring, first with every
eligible edge and then with both branch lengths at least 1/L. Estimate
distance quartiles separately in each protein. Never choose coefficients
by inspecting these trends. Give each eligible protein equal weight.
Use 10,000 shared paired draws of entire genes with seed 91183 and
percentile intervals. Keep all undefined cases visible.

1. Test the incremental decrease in the absolute log near/far contrast
   for global plus contact over global alone under the ordinary
   empirical_all urn. Evaluate codon in parallel. Compare equal total
   coefficient limits, a fixed total, the duplicate global predictor,
   matched linear and shuffled neighbors. Examine all four quartiles,
   count prediction, conditional N/S odds and site allocation. A flatter
   curve without improved prediction or specificity will not justify
   adopting a structural correction.
2. For site allocation evaluate the training-fold mean of the 8 Å
   Gaussian mirrored predictor with coefficient −4, against global decay
   and against the fixed orientation swap with the same coefficient.
   Use the raw and centered controls with −4 and +1 as before. Keep
   total expected N fixed, and measure near/far and count changes
   separately. The site and pair questions have different outcomes.
   No weights or site summaries are transferred by aligning different
   proteins.
3. Treat all other variants as exploratory. Any additional method
   trained on the earlier enzyme panel must specify the fitting and
   scoring procedure before examining these new outcomes. The same
   mammalian taxa, Cα geometry and inference code are reused. This is
   a test across proteins within one pipeline.
