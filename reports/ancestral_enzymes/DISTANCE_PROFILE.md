# Checking the middle distance bands

The primary analyses compare Q1 with Q4. That contrast can miss a
U-shaped pattern and can improve while intermediate bands get worse.
Add this sensitivity check before inspecting the results across the
mammalian enzymes and the reconstructed simulation panels. Keep every
model fit, sample and quartile assignment fixed. Use no distance-based
calibration.

For each gene or replicate let r be the vector of four log pooled ωC
values. For real data the descriptive reference is a flat profile. For
simulated data subtract the four corresponding **generating target** log
values, which can depend on distance. Compute the root mean square (RMS)
of the four residuals after subtracting their mean. A constant multiplier
of all four estimates cancels. A positive paired gain means this RMS
decreased. Keep zero, negative, empty and nonfinite bands undefined for
the whole profile. Give counts of both valid and excluded comparisons.

For interpretation, project the centered residuals on the equally spaced
quartile ranks using the unit vector (3, 1, −1, −3) / √20. A positive
coefficient indicates a decreasing trend with distance. The **linear RMS**
is half its absolute value. The **remaining RMS** is the length of the
orthogonal remainder divided by two. Squared components add to squared
total RMS. A quartile rank is neither a branch length nor an estimate of
the physical decay rate.

* For the 37 genes, use the same 10,000 paired gene draws and all clade
  holdouts for the original N-only and bounded fits. For ordinary codon
  and empirical_all counts use the refits that exclude sister pairs. Compare
  contacts with the unadjusted baseline, global, linear-neighbor and
  shuffled controls. Include the joint global and contact decay versus
  global, and bounded contact versus constant. Repeat in terminal pairs.
* On simulations use the same complete seed blocks, fitted-distance bands
  and 5,000 paired draws as the main panels. Report the single-rate decay
  results and the four-category bounded and decay results. Compare to the
  true profile for each scenario, including nonflat focal signals. Check
  the algebra using flat, tilted and curved profiles with known errors.

Give each band equal weight. The measurements share sequences and can be
noisy, particularly when one band has very few synonymous matches.
Flatness in real data is a measure of stability only. This check cannot
identify which variation is biological.

## Reproduction

Run after the [enzyme](README.md), [standard](STANDARD.md),
[bounded](../ancestral_coupling/README.md) and
[simulation](../ancestral_transfer/README.md) steps using their source
environment. Inputs for each simulation are the compact per-seed NPZ
files and their panel settings. Use the corresponding single-rate or
four-category fit directory. For controls, supply scores from the two
development proteins and add `--controls` to the empirical command.

```sh
d=reports/ancestral_enzymes
python "$d/check_distance_profile.py"
python "$d/distance_profile.py" empirical "$work/summary/genes.tsv" \
  "$work/bounded/genes.tsv" "$work/standard/genes.tsv" "$work/profile.tsv"
python "$d/distance_profile.py" simulation "$work/single" "$work/single_profile.tsv"
python "$d/distance_profile.py" simulation "$work/four" "$work/four_profile.tsv"
```

The algebra checks include an exactly recovered tilted truth, a curved
profile with identical extremes, invariance to a common change of scale,
quartile reversal, a zero middle band and paired draws with a missing
replicate. For each contrast the two reported means use the same set
of complete profiles.
