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
