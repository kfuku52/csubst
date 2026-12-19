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
