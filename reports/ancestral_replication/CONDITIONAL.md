# Does structural information remain within sites of similar variability and packing?

The [taxon refits](../ancestral_taxa/README.md) showed reproducible site
allocation gains and much smaller changes to the near/far contrast from
a background average of a mirrored 8 Å predictor. Spatially correlated
evolutionary rates can produce a similar pattern [in simulation](../ancestral_sidechain/RATES.md).
Specify two diagnostics before computing them or examining the new
protein panel's results. Keep these separate from the [primary tests](PROTOCOL.md).

## A single background for each set of focal pairs

Use the same sister-excluded pairs in the 37 mammalian, 17 nonmammalian
and 30 additional protein fits. For each training fold compute the
site mean of the Gaussian mirrored contrast at width 8 Å as in the taxon
study. Compare the indicated orientation with a fixed random orientation
shared by all pairs of each protein (seed 73129) at coefficient −4. Use
the ordinary empirical_all urn and codon expectations after global decay.
The focal site itself and at least one complete mirrored offset must be
observed for a pair to contribute to the mean. Use zero tilt in a test
cell without that support or without training support.

Multiply each focal expected N by exp(−4 times the site mean) and apply
a **single normalizer per scored fold**, so the global prediction's
total N is preserved on that set. Compare this application to the earlier
normalization over all held-out folds combined. Allocation scores must
agree, and near/far ratios or count scores can differ. This is the
setting for a single prechosen group of focal branches. Reconstruct
the global comparison and the original allocation gain independently.
The previous positive result for the position of matching changes
does not guarantee a useful change in ωC.

## Conditional allocation

In each held-out pair, hold the predicted mass within each stratum
fixed at its value under global decay. Apply the same −4 tilt to sites
in a stratum, normalizing probabilities within that stratum. Do this
only for cells with support in both training and testing. All other
cells are unchanged. This leaves the N count for every pair fixed,
hence it tests where matches occur without affecting ωC. The log score
gain, divided by total observed N including unsupported sites, equals

    sum over supported cells of y[p,i] (−4 z[p,i] − log A[p,g(i)]),

where A is the ratio of tilted to initial predicted mass within a pair
and stratum. A cell with positive observations and zero expected
probability makes the allocation comparison undefined. Unobserved
groups with zero mass contribute zero. No pseudocounts are used.

* For a supported site compute its usual divergence as the mean
  parental TV at that position across its available training pairs.
  Compute weighted contact number as the sum of inverse squared Cα
  distances to other mapped residues with absolute alignment offset
  greater than two. Also count contacts within 8 Å at such offsets.
* Form four strata by quartiles of training-site divergence alone,
  four by weighted contact number alone, and their joint 4×4 strata.
  Assign ties to the same lower group. For these quantiles use eligible
  sites in the training partition alone. Also use joint 8×8 strata,
  4×4 with discrete contact degree instead of weighted contact number
  and a reference with one stratum of all supported sites.
* The primary conditional comparison is against both the unchanged
  allocation and the same tilt with mirrored orientations swapped in
  the 4×4 joint groups. Add a diagnostic that also fixes the mass by
  quartiles of mean local divergence in the sequence (mean of eligible
  training site divergences at offsets 1 or 2). Retain a separate group
  for missing sequence neighbors.
* Give each gene equal weight. Resample whole genes as in the primary
  comparison. Report uncertainty, eligible fractions and changes in
  score, including the possibility that normalizing on small groups
  removes almost all opportunity to improve. A residual gain within
  coarse strata can still be due to finer rate differences. Conversely
  a loss of gain can be due to the restricted support or overconditioning.
  This comparison cannot establish an effect of a particular mutation.

## Reproduction

Use the [same source environment](README.md) and directories as above,
the [original clade fits and signed curves](../ancestral_sidechain/SIGNED.md)
and the [taxon refits and predictions](../ancestral_taxa/README.md). The
raw N site projections are checked against the existing clade predictions.
For this additional diagnostic the S expectations are from the printed
count files. The conditional site score uses N only. The pair odds score
is undefined for the few genes with positive S at printed zero expectation.
See the [precision controls](../ancestral_enzymes/QUALITY.md).

```sh
d=reports/ancestral_replication
python "$d/check_conditional.py"
python "$d/conditional.py" enzymes "$work/fits" "$work/c-enzymes"
python "$d/conditional.py" taxa "$work/other-fits" "$work/c-taxa"
python "$d/conditional.py" replication "$work/replica-fits" "$work/c-replication"
python "$d/evaluate_conditional.py" enzymes "$work/c-enzymes" "$work/signed-curves" "$work/results-enzymes"
python "$d/evaluate_conditional.py" taxa "$work/c-taxa" "$work/taxa-predictions" "$work/results-taxa"
python "$d/evaluate_conditional.py" replication "$work/c-replication" "$work/replica-scores" "$work/results-replication"
```

The [scalar check](check_conditional.py) computes the normalized probability
of each supported site explicitly. It agrees with the grouped computation
for 48 examples including missing cells, zero mass and strata containing
one site. Perturbing all focal divergences leaves the partitions unchanged.
The independent earlier predictor also recovers the effects with each
type of normalization.
