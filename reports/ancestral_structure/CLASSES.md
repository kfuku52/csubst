# Do changes of amino-acid class in contacting residues help?

The [earlier comparisons](README.md) use total variation between
parental amino-acid distributions. A move between two point masses
has distance one even for residues in the same exchangeability group.
Test whether retaining only differences between groups in the
surrounding structure improves the prediction. The earlier results,
including the additional 35-protein panel, are known. Specify this
exploratory check before fitting these predictors.

## Definition

Keep the observations and all ordinary model expectations for
**20 amino acids**. In particular a match is still `any2spe` at a
specific amino acid. Only the divergence used as a predictor changes.
Use the six groups in CSUBST's [Dayhoff option](../../csubst/recoding_config.py),
AGPST, DENQ, HKR, ILMV, FWY and C. Sum the probabilities in each
group in each parent before taking half the L1 distance. This is a
contraction, bounded by the original site distance. A change in a
point mass within one group now gives zero. Reuse the 8 Å contacts,
exclusion of sequence offsets up to two, linear and random neighbors
of the same degree, and the common pair-site support.

Use the same background and clade holdouts as the [contact study](VALIDATION.md).
Let G be the original whole-sequence predictor excluding each focal
site. Fit its slope s on the background by conditioning on site totals,
with 0 ≤ s ≤ ln(100). For each proposed predictor T, maximize the same
objective over 0 ≤ t ≤ s, using the site-normalized multiplier

    exp(−(s − t) G − t T).

The sum of the slopes stays fixed at s. The local and global
distances retain the same range [0, 1]. In typical data the reduced
distances may have less variation. Unsupported cells retain their
original expectations. Fit t separately in each training block and
use no observed counts or distances from the focal block for fitting.
Partial use of the focal data in ancestral reconstruction and in the
ordinary urn baseline remains as before.

* The primary candidate replaces part of G with the six-group
  contact divergence. Compare to G alone and to replacing the same
  slope budget with the original twenty-state contact predictor.
* Compare it to the six-group divergence of linear neighbors, random
  neighbors and the other sites across the whole sequence. As a
  separate control assign the 20 residues to groups of the original
  sizes by one random permutation with seed 849700, fixed across all
  genes, folds and baselines. This is a negative control, with no
  permutation p-value.
* Also fit six-group contact and whole-sequence divergence separately.
  Test replacing part of the latter with the former using the slope
  fitted to six-group whole-sequence divergence.

## Evaluation plan

Check the 35 additional proteins and the 30 earlier replication
proteins separately. Use the enzyme and nonmammal panels as
diagnostics. Compare the reduction of the absolute log near/far
contrast and the change in N log score per observed N, first for the
ordinary urn and separately for codon. Require gains on both outcomes
and both panels over G and a benefit specific to the contact features.
Inspect all four bands, continuous [offset slopes](CONTINUOUS.md), the
N/S score and the predicted location of matches. Record the frequency
of zero global slopes and the fraction allocated to T when s is
positive. Report floor-one sensitivity and paired protein bootstrap
intervals using seed 91183 and 10,000 draws. An apparent improvement
in real proteins would still require recovery of known shifts.

Check the grouped distributions by explicit aggregation, invariance
to amino-acid column order, a within-group substitution, missing
support and contraction. Check training optima and site totals,
unaltered prediction after changing withheld observations, the two
original twenty-state predictions against archived values, and
recovery of the global baseline at zero replacement.

## Results

The six-group contact predictor did not meet the criteria. Against the
same fitted global slope, replacing some of it by contact differences
between residue classes increased the absolute near/far log contrast
and lowered the N count score on average in both mammalian test panels
under both baselines. Each row compares the same genes. Positive gains
favor the replacement. Intervals resample whole genes in pairs.

| Protein panel | Baseline | Smaller contrast | Decrease in absolute log contrast [95% interval] | Change in log score per observed N [95% interval] |
| --- | --- | ---: | ---: | ---: |
| 30 | Urn | 6/30 | −0.01213 [−0.02456, 0.00029] | −0.00192 [−0.00501, 0.00023] |
| 30 | Codon | 4/30 | −0.01121 [−0.01981, −0.00336] | −0.00100 [−0.00228, −0.00011] |
| 35 | Urn | 7/35 | −0.00961 [−0.01789, −0.00184] | −0.00037 [−0.00108, 0.00031] |
| 35 | Codon | 10/35 | −0.00172 [−0.00959, 0.00702] | −0.00054 [−0.00138, 0.00015] |

These changes were small relative to the original differences between
genes. In the 35 proteins the mean absolute contrast in the urn
increased from 0.64512 to 0.65473. Requiring each of the 16 raw totals
to reach one left 26 genes, with a change in the unfavorable direction
of 0.01271. All four mean changes in both primary outcomes still favored
the global control with this restriction. The four-band log dispersion
and the absolute slopes against distance ranks and branch lengths also
increased on average in all four full-sample comparisons.

Using the six-group contact term alone reduced the absolute contrast
relative to the unadjusted urn by 0.01973 and 0.01854 in the 30 and
35 proteins. Yet, at a fixed total slope, the corresponding reductions
relative to the twenty-state contact replacement were −0.00786 and
−0.00567. Both the contrast and count score favored the twenty-state,
random-neighbor and scrambled-letter replacements on average in each
of the four comparisons. Many individual intervals crossed zero.
The fixed permutation provides a check on specificity, without a
claim of significance.

The replacement coefficient was positive in 183/450 and 195/525
urn fits and 158/450 and 182/525 codon fits. The fitted global slope
was zero in 108 and 139 urn fits and 101 and 125 codon fits. Among
proteins with a positive global slope in at least one block, the mean
fraction assigned to contacts, averaging eligible blocks and then
proteins, was 18.6% and 23.3% for the urn and 15.2% and 22.3% for
codon. The replacement was active in many fits without providing a
reproducible advantage. The primary criteria failed, so this candidate
was not advanced to a separate signal-recovery experiment.

Across the six earlier panels, both changes favored G on average
in each of the 12 panel-by-baseline combinations. These are related
comparisons. The [3,264 profiles](class_genes.tsv) cover 136
gene-by-taxon combinations, 102 distinct genes and 439,361 pairs.
The distance fits on both scales were finite throughout. Explicit
resampling reproduced all [2,808 effects](class_effects.tsv), and
running the two primary panels alone reproduced their rows byte for
byte. See the [reserved eight proteins](confirmation/README.md#results)
for a separate test where the count score changed direction.

## Reproduction

Use the [continuous analysis](CONTINUOUS.md#reproduction) fit and
distance directories. The same CSUBST 1.19.14 source at b058daa,
macOS arm64, Python 3.12.15, NumPy 2.5.5, pandas 3.1.2 and SciPy
1.18.1 were used. The [numerical check](check_parent_classes.py)
compared 168 constrained fits with an independent bounded optimizer
including both endpoints. The maximum objective gap was 5.69 × 10⁻¹⁴
or less. It also checked that changing held-out responses cannot
alter the fitted weights or predictions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_structure
python "$d/check_parent_classes.py"
mkdir "$work/classes"
for pair in enzymes/fits replication/replica-fits validation/validation-fits \
    taxa/other-fits outside/outside-fits validation_outside/new-taxa-fits
do
    sample=${pair%/*}
    python "$d/class_inputs.py" "$sample" "$work/${pair#*/}" "$work/distance-$sample" "$work/classes/$sample"
done
python "$d/evaluate_classes.py" "$work" "$work/classes" "$work/class-summary"
python "$d/check_additional_tables.py" --classes "$work/class-summary"
```
