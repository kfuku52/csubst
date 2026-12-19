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

## Conditional results

The two columns headed 4 × 4 show the gain in allocation score per
observed N match while preserving the original predicted mass in
each variability and packing stratum. The first compares to the
unchanged prediction, the second to the swapped orientation. The
single-stratum column measures the same gain over the unchanged
prediction on the same supported cells without this conditioning.
Intervals resample genes.

| Panel | Reference | One stratum | 4 × 4 [95%] | 4 × 4 vs swap [95%] |
| --- | --- | ---: | ---: | ---: |
| 37 enzymes | Urn | 0.00724 | −0.00021 [−0.00337, 0.00288] | 0.00168 [−0.00231, 0.00562] |
| 37 enzymes | Codon | 0.00622 | −0.00174 [−0.00483, 0.00145] | 0.00035 [−0.00382, 0.00467] |
| 30 other proteins | Urn | 0.00382 | −0.00063 [−0.00401, 0.00254] | 0.00264 [−0.00097, 0.00655] |
| 30 other proteins | Codon | 0.00493 | −0.00021 [−0.00324, 0.00278] | 0.00359 [−0.000002, 0.00737] |
| 17 nonmammalian genes | Urn | 0.03436 | −0.00079 [−0.01077, 0.00864] | 0.00617 [−0.00541, 0.01670] |
| 17 nonmammalian genes | Codon | 0.03861 | 0.00169 [−0.00881, 0.01259] | 0.00894 [−0.00281, 0.01990] |

All six intervals for the one-stratum gain excluded zero. All twelve
4 × 4 intervals included zero. The observed mass with at least two
choices in a stratum averaged 86.2%, 79.0% and 96.3% in the three
panels in table order, almost unchanged from the one-stratum support.
Even the 8 × 8 partition retained 85.4%, 78.0% and 94.9% of the mass.
The result is consistent with a persistent effect of site variability
and packing. It gives little evidence for additional information from
the particular mirrored orientation within the joint strata.

With a single normalizer per test fold, the unconditional urn reduction
in the absolute near/far log ratio was 0.00041 [−0.00025, 0.00117]
on the enzymes, 0.00057 [−0.00018, 0.00146] on other proteins and
0.00452 [0.00184, 0.00704] outside mammals. The codon estimates were
0.00032, 0.00005 and 0.00332. These small changes do not carry over
to the strictly conditional experiment, which fixes all pair totals.

The four tables below concatenate the results of the three commands
above, adding the panel as the first column to each block. The table
of genes contains the two orientation scores and support fractions.

[Per-gene conditional scores](conditional_genes.tsv) ·
[Conditional contrasts](conditional_effects.tsv) ·
[Per-gene profiles](conditional_profiles.tsv) ·
[Normalization contrasts](conditional_comparisons.tsv)
