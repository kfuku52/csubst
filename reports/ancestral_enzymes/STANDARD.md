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
