# Applying the adjustments to the ordinary count models

The primary clade analysis estimated N-only rates outside both tested
folds. It included the all-branch empirical urn as an unadjusted reference.
Here we also **adjust that reference directly**. Compare the standard
`empirical_all` urn and the codon model on the same 37 fitted alignments
and on the development controls. This is a supplemental comparison,
specified before inspecting the panel-level scores.

Hold ECMK07+F+R4 fixed across expectations. This isolates the count model.
It differs from asking the current CSUBST CLI to refit its default
ECMK07_GY0K+F+R4. Keep ordinary separate-edge pair counts and all-branch
baselines fixed, including the original S channel. The urn weights include
the scored branches by construction. The held-out part concerns the
added calibration. The codon model and reconstruction also use the whole
alignment.

For each pair of clade folds, estimate [contact decay](../ancestral_neighborhood/README.md)
and [bounded agreement](../ancestral_coupling/PROTOCOL.md) on pairs that
touch neither fold. Apply them to the held-out pairs. The primary subset
for this follow-up excludes sister pairs from both calibration and
evaluation, matching the CLI's default sister exclusion. Recalculate
distance quartiles after removing sisters. Repeat with sisters included
and check terminal-only results within each run. Keep edges ancestral to
one another excluded throughout. Cross-check the inclusive codon results
against both earlier implementations. A separate check against the
ordinary CLI verifies the filtered pair keys and reconstructed counts
on the development examples.

For each baseline contrast the contact-only fit to no adjustment, and
the joint global and contact decay to global alone. For the bounded
correction compare contact against constant and global agreement. Retain
linear and shuffled controls. Examine the same paired changes in held-out
count predictions, conditional allocation among sites, N/S odds and the
near/far absolute log ratio. Give each gene equal weight and use the
same 10,000 resampled gene sets as in the original panel. These estimates
do not test a biological null or select a new default.

## Development examples

The usual sister filter retained 8,446 PEPC and 1,682 PGK pairs. Both CLI
runs matched the independently filtered pair keys, distances and four
counts (relative tolerance 1e−9, absolute 1e−12). Restricting both edges
to the clade holdouts retained 7,545 and 1,426 pairs. Including sisters
reproduced the previous codon predictions and within-pair allocation
changes for both families of corrections. A separate [isolation
check](check_standard.py) perturbs sibling outcomes and outcomes on every
pair touching a withheld clade. Neither changes held-out predictions after
filtering.

These are the near/far ωC ratios with sisters excluded throughout.
All values come from the [development scores](standard_development.tsv).
The other controls, quartiles and prediction gains are in the same table.

| Gene | Count model | No adjustment | Contact decay | Global decay | Global + contact decay | Bounded contact |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEPC | empirical_all | 1.754 | 1.569 | 1.043 | 1.050 | 1.816 |
| PGK | empirical_all | 1.698 | 1.570 | 1.320 | 1.352 | 1.532 |
| PEPC | codon | 0.814 | 0.773 | 0.661 | 0.671 | 0.813 |
| PGK | codon | 1.770 | 1.635 | 1.525 | 1.567 | 1.777 |

In the two urn analyses the global decay removed more of the distance
trend than the structural predictor. In PEPC the codon model starts below
one. Increasing the predicted N count for close relatives moves the
ratio farther away from one. Contact decay improved the N count score on
all four examples but worsened the conditional allocation among sites on
all four. These outcomes distinguish a good count mean from a specific
effect of the contact map.

## Reproduction

Continue with the [enzyme inputs and fits](README.md) and
[bounded predictions](../ancestral_coupling/README.md) using the same
environment. The first command runs the synthetic checks and makes new
CSUBST searches on copies of the bundled fits. Skip the second command
if the output was already computed. During a long panel run, append
`--available` to the final command and later use `--resume` with the
same inputs and program version to finish it. Fresh control runs must
use new directories.

```sh
d=reports/ancestral_enzymes
c=reports/ancestral_coupling
python "$d/check_standard.py" --reference "$work/controls" "$work/filtered"
python "$c/empirical.py" "$work/controls" "$work/controls" "$work/control-coupled" --controls
python "$d/standard.py" "$work/controls" "$work/controls" "$work/control-coupled" \
  "$work/standard-development" --controls "$work/filtered"
python "$d/standard.py" "$work/fits" "$work/predictions" "$work/coupled" "$work/standard"
```

## Results in 37 enzymes

There were 142,440 non-sister pairs, including 45,859 terminal pairs,
in the clade holdouts. For each gene pool the four counts separately
in the first and fourth parent-distance quartiles. The mean absolute
log ratio of these two ωC estimates measures the size of the trend in
either direction. Mean values are given below. A difference between
column means equals the paired difference when every gene has a defined
ratio, as here.

| Model | Unadjusted | Contact decay | Whole sequence | Whole sequence + contacts | Bounded contacts |
| --- | ---: | ---: | ---: | ---: | ---: |
| empirical_all urn | 0.4861 | 0.4557 | 0.3538 | 0.3367 | 0.4901 |
| Codon | 0.3731 | 0.3525 | 0.2841 | 0.2753 | 0.3797 |

* Relative to the unadjusted reference, contact decay reduced this
  magnitude in 34/37 genes for the usual urn and 29/37 for the codon
  model. The paired mean reductions were 0.0304 [0.0183, 0.0431] and
  0.0206 [0.0094, 0.0318]. Whole-sequence divergence reduced the same
  measure by 0.1323 [0.0939, 0.1692] and 0.0889 [0.0503, 0.1270].
* Adding a contact term to the global urn decay gave a further 0.0171
  [0.0100, 0.0248] reduction. On terminal pairs the reduction was
  0.0144 [0.0052, 0.0258]. With the codon model, the corresponding
  changes were 0.0088 [−0.0004, 0.0177] and 0.0015 [−0.0087, 0.0113].
  Adding a second predictor also increases the allowed total decay.
  See the [slope controls](SLOPES.md).
* For the urn, adding contacts changed held-out count score by +0.00161
  [−0.00061, +0.00406] per N match, and the conditional allocation score
  by −0.00455 [−0.00717, −0.00212]. For codons the changes were +0.00060
  [−0.00069, +0.00204] and −0.00412 [−0.00693, −0.00166]. Thus the
  additional predictor worsened localization of matches in both models.
* The contact-only urn decay produced a **larger** absolute log ratio
  than the same decay fitted with shuffled neighbors, by 0.0154
  [0.0046, 0.0267]. There was little separation from linear neighbors.
  With bounded agreement, actual contacts improved the urn count score
  relative to global agreement (+0.00054 [0.00011, 0.00101]) without
  reducing the distance trend (−0.00252 [−0.00585, +0.00101] reduction).

![Paired changes using the usual sister exclusion](standard_effects.png)

The intervals resample genes. A point estimates the average effect on
one metric, independent of how the method was fitted. With two rounded
S expectations of zero at positive S observations, 35 of 37 genes
contributed to the urn odds scores. The [numerical checks](QUALITY.md)
retain all genes and investigate this issue. The [N/S-calibrated
fits](../ancestral_coupling/ODDS.md) retained little of the extra near/far
change from contact decay, giving reductions of −0.00288 [−0.00757,
+0.00100] for the urn and +0.00151 [−0.00033, +0.00334] for codons.

[Per gene](standard_genes.tsv) · [Paired changes](standard_contrasts.tsv) ·
[Calibrated estimates](standard_odds_genes.tsv) · [Calibrated changes](standard_odds_contrasts.tsv) ·
[Weights](standard_odds_weights.tsv) · [Figure data](standard_effects.tsv)

To produce all tables including the N/S controls, use this in place of
the last command above. The original adjustment and additional fits use
the same counts, projections, masks and settings.

```sh
python "$d/standard.py" "$work/fits" "$work/predictions" "$work/coupled" \
  "$work/standard-odds" --profile-odds
python "$d/plot_standard.py" "$work/standard-odds" "$work/standard-plot"
```
