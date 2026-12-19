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

## Results on 37 mammalian proteins

[All paired profile comparisons](profiles.tsv) · [Coefficient limit controls](SLOPES.md) ·
[Single-rate simulation results](../ancestral_transfer/README.md)

The following values are gene means of the centered log RMS across
all four quartiles, on the same 142,440 sister-excluded pairs. Smaller
values indicate less variation with distance. The contact-only and global
columns refer to the site-conditioned exponential adjustment.

| Baseline | Original | Contact | Linear | Shuffled | Global | Global + contact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empirical_all | 0.21568 | 0.20660 | 0.20550 | 0.20175 | 0.17663 | 0.17263 |
| Codon | 0.22154 | 0.21575 | 0.21527 | 0.21641 | 0.20287 | 0.20092 |

With the ordinary urn, contact-only decay reduced RMS by 0.00908
[0.00587, 0.01229]. It lost 0.00486 [0.00151, 0.00840] to the shuffled
control. Adding contacts to global improved RMS by 0.00400 [0.00248,
0.00550] in the urn and 0.00195 [−0.00005, 0.00397] in the codon model.
The improvement was concentrated in the linear component (+0.00691,
+0.00379). The remaining components showed little benefit (−0.00085,
−0.00062). These reductions in component magnitudes need not sum to
the reduction in total RMS.

Restricting evaluation to terminal pairs gave incremental gains of
+0.00076 [−0.00131, 0.00268] and −0.00135 [−0.00383, 0.00087].
With all non-sisters but equal limits on total decay, the changes were
−0.00053 and +0.00026. The four-band comparison therefore gives the
same caution as the extreme quartiles. The bounded contact model gave
RMS 0.21713 and 0.22641, both above the corresponding original RMS.
