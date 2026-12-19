# Can background branches identify the source of a distance trend?

The [protocol](PROTOCOL.md) fixes two distinct interpretations of the same
focal sequences. In one, increased convergence towards close relatives also
occurs in background branches. In the other, it occurs only on focal branches.
The calibration sees the background branch pairs when estimating the decay.
Both cases share the same endpoint sampling on focal branches. Reconstruction
from tips can still give different inferred counts.

## Generator checks

[The simulator](generator.py) uses the bundled PEPC and PGK trees, codon
frequencies and the earlier contact maps. The generating counts are integrated
over parental states. A spectral calculation using detailed balance matched
direct matrix exponentials at five distances for all ten rate matrices per
protein. The [checks](check_simulation.py) compare the generating means
against independent samples before ancestral reconstruction, using 512 seed
blocks per protein (100000–100511 and 102000–102511), each with nine arms.

| Protein | Setting | Expected N matches | Sample average |
| --- | --- | ---: | ---: |
| PEPC | Variable N rates | 56.35 | 56.30 |
| PEPC | Spatial background | 96.72 | 95.85 |
| PEPC | Drift or focal signal | 68.46 | 68.54 |
| PGK | Variable N rates | 7.54 | 7.56 |
| PGK | Spatial background | 13.69 | 13.40 |
| PGK | Drift or focal signal | 10.85 | 10.72 |

In the [72 cells](generator.tsv) defined by protein, scenario and quartile
of generating distance (numbered 0 to 3), the largest absolute discrepancy
in Monte Carlo standard errors was 2.88 for N and 1.62 for S. These cells
are correlated. All 1,024 drift/signal comparisons matched every focal
endpoint exactly. The checks also verify that coupling preserves event
indicators and that the spatial and non-spatial controls exclude adjacent
codons. This audit concerns the generator only.

## Reproduce

Use the environment from [CONTRIBUTING.md](../../CONTRIBUTING.md) with
IQ-TREE on PATH. The audit used the CSUBST Python sources at b058daa on
macOS arm64, Python 3.12.15, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and
ETE 4.4.0. Run from the repository root in a fresh directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
python reports/ancestral_transfer/check_simulation.py "$work/generator.tsv"
```

## Recover the counts from tips

[fit_panel.py](fit_panel.py) fits each alignment with IQ-TREE 3.1.4 and
runs both CSUBST searches. For each refit the urn and codon searches must
agree on the pair keys, distance and observed N and S counts. The analysis
also reconstructs observed N counts and empirical_all expectations from
site-level projections and checks them against the CLI output.

[prediction.py](prediction.py) trains N site and route rates on eligible
branches excluding the focal tips. The decay fit uses only background
terminal pairs. Training and focal pairs are disjoint in branch IDs. The
inferred tree, posterior reconstruction, branch totals and pooled S
reference still depend on the full alignment. The main effects use
[the same definitions and supported cells](../ancestral_neighborhood/README.md).
Two additional global predictors use every supported position outside
the focal site or its contiguous eighth of the alignment. These are
sensitivity checks for information reuse.

```sh
python reports/ancestral_transfer/check_prediction.py
python reports/ancestral_transfer/fit_panel.py "$work/main" --jobs 4
```

The runner keeps one compressed NumPy file per alignment, with training
pairs followed by the focal pairs in `test`. Each file contains the pair
keys, four count components for both models, fitted and generating distances,
observed generating counts before reconstruction, slopes, pooled expectations
and checksums of focal endpoints. The `truth` columns for the focal pairs
are distance, background N, background S and generating N. Pass `--keep-fits`
only for small pilots to inspect the full CLI and IQ-TREE artifacts. Use
`--resume` with the same settings if a job is interrupted. Completed files
are kept after fitting. Failed fits retain their work directory for diagnosis.
The runner checks settings, software versions and a digest of source inputs
before resuming. IQ-TREE and CSUBST each use a single thread per worker.

## Evaluate the panel

```sh
python reports/ancestral_transfer/check_score.py
python reports/ancestral_transfer/panel_score.py "$work/main" "$work/summary"
```

[panel_score.py](panel_score.py) sums the four counts within each fitted
distance quartile and over all focal pairs. It computes bias, mean absolute
error (MAE) and root mean squared error per replicate on the natural log
scale. The contrast is log ωC in Q1 minus log ωC in Q4. A negative change
in MAE favors the candidate over N with the second moment. Undefined logs
are counted, with paired comparisons restricted to blocks where both
estimates exist. No pseudocounts or minimum-count thresholds are used.
The generating-distance analysis uses the same fits with different bins.

An intercept multiplies the expected N counts by the pooled ωC on background
pairs under the unadjusted N second-moment model. It cannot change the
within-alignment log contrast. The `scaled_` variants apply this same
intercept to the fitted decay. For `true_endpoints` use realized endpoint
counts and exact expectations. For `true_expectations` use reconstructed
counts and exact expectations. Both are simulation diagnostics.

Pooled comparisons sum counts across independent alignments before taking
ratios. Each of 5,000 bootstrap draws resamples seeds with replacement, with
identical weights across arms and methods within a protein. The shift is the
difference of the two pooled log estimates. Level recovery is the ratio
of the two excesses, (exp(estimated shift) − 1) / (exp(target shift) − 1),
when there is a positive excess to recover. It is a paired contrast, which
can look accurate in the presence of a common scale bias. The scripts
also record all four quartiles and per-replicate slopes and diagnostics.

## Results with 1,728 single-rate refits

[Accuracy by method](accuracy.tsv) · [Generating-distance bands](ablation.tsv) ·
[Paired driver comparisons](driver_changes.tsv) · [Four-band profiles](profiles.tsv) ·
[Paired shifts](shifts.tsv) · [Support](support.tsv) ·
[Per-seed counts](diagnostics.tsv) · [Fitted coefficients](slopes.tsv)

All 96 seed blocks per protein were complete across the nine scenarios.
Each alignment was refitted under ECMK07+F. The primary measure below is
mean absolute error of the **log near/far contrast against its generating
target**. Smaller values are better. N2 denotes the N-only urn with
second moment. The last three columns recalibrate that same starting
point. The ordinary urn column uses empirical_all.

| Protein | Generating scenario | Codon | Urn | N2 | Contacts | Global | Global + contacts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | Rates | 0.350 | 0.339 | 0.329 | 0.325 | 0.325 | 0.323 |
| PEPC | Contact | 0.381 | 0.388 | 0.353 | 0.299 | 0.280 | 0.274 |
| PEPC | Random | 0.395 | 0.391 | 0.357 | 0.327 | 0.284 | 0.281 |
| PEPC | Drift | 0.526 | 0.546 | 0.510 | 0.467 | 0.363 | 0.364 |
| PEPC | Focal signal | 0.370 | 0.367 | 0.354 | 0.349 | 0.346 | 0.346 |
| PGK | Rates | 2.369 | 2.321 | 2.318 | 2.314 | 2.321 | 2.323 |
| PGK | Contact | 1.417 | 1.407 | 1.401 | 1.398 | 1.393 | 1.396 |
| PGK | Random | 1.543 | 1.512 | 1.508 | 1.511 | 1.509 | 1.514 |
| PGK | Drift | 1.933 | 1.899 | 1.889 | 1.874 | 1.857 | 1.858 |
| PGK | Focal signal | 1.802 | 1.751 | 1.745 | 1.748 | 1.754 | 1.754 |

No reconstructed N or S quartile total vanished. The minimum of the
four N totals was below 1 in 425/864 PGK alignments and 0/864 PEPC
alignments. The realized true-endpoint diagnostic had undefined log
contrasts in 187 PGK alignments. In the flat arm alone, this affected
54/96 replicates. A comparison restricted to those defined diagnostics
selects against sparse outcomes. Even with the exact expected N and S
counts, reconstruction gave PGK MAE 1.384 in the contact arm. Treat
single-alignment estimates with little N or S support cautiously.

### How much of the gain is specific to the spatial driver?

The following exploratory comparison uses identical seed indices for
both simulation arms. Within each seed and arm, subtract the candidate
error from the control error. Subtract the random-driver improvement
from the contact-driver improvement before resampling. A positive
interaction favors a spatial explanation. The two arms differ in the
positions of their drivers and the resulting background means. An
interaction does not by itself demonstrate better accuracy than the
control in the contact arm. Intervals use the same 5,000 draws as above.
They are descriptive across multiple comparisons.

* In PEPC, contact decay reduced MAE by 0.05396 [0.03526, 0.07208] over
  N2 when contacts drove coupling. Its interaction was +0.02421
  [0.00986, 0.03764]. In the contact arm it beat linear and shuffled
  neighbors by 0.02576 and 0.03908. Global decay reduced MAE by 0.07287,
  giving a larger improvement with little driver specificity.
* Adding contacts to global decay reduced PEPC MAE by 0.00642
  [−0.00039, 0.01349] in the contact arm, with interaction +0.00317
  [−0.00320, 0.00958]. There was a small improvement in centered
  four-band log RMS error (+0.00185 [0.00068, 0.00309]), including
  an interaction of +0.00115 [0.00013, 0.00220].
* The same additional contact term changed PGK contrast MAE by a
  reduction of −0.00294 [−0.01882, 0.01305] and had interaction
  +0.00230 [−0.00882, 0.01435]. The four-band improvement was
  −0.00014 [−0.00343, 0.00305]. The weak spatial gain did not
  consistently carry across these two scaffolds.

### Distinguishing a shared background from a focal signal

For identical focal sequences in the paired signal and drift scenarios,
the generating shift in pooled log level was +0.195 for PEPC and
+0.364 for PGK. Unscaled global decay recovered 7.0% and 6.8% of the
excess on the ratio scale. Including the background multiplier raised
recovery to 104.6% [96.4%, 112.6%] and 84.6% [71.2%, 99.1%].
The multiplier alone recovered 104.8% and 85.2%. Its benefit concerns
a **relative change between backgrounds**. It had mixed effects on
single-alignment level error. For instance in PEPC the N2 error fell
from 0.396 to 0.139 under contact dependence and rose from 0.140 to
0.155 under drift.

The paired shift in the near/far contrast has a separate target. In
PEPC the generating shift was +0.350. Contact decay yielded +0.059 and
global decay +0.277. In PGK the target was +0.312 and the two estimates
were −0.004 and +0.044. A scale adjustment cancels exactly within each
alignment's contrast. Across pooled alignments it can reweight seeds.
The scale and the distance component need separate validation.

Run the following checks and comparisons after the panel above.

```sh
python reports/ancestral_transfer/check_driver.py
python reports/ancestral_transfer/driver.py "$work/main" "$work/driver"
python reports/ancestral_enzymes/check_distance_profile.py
python reports/ancestral_enzymes/distance_profile.py simulation "$work/main" "$work/profiles.tsv"
```

## Four-category reconstruction on new seeds

The [additional experiment](../ancestral_coupling/PROTOCOL.md#four-category-panel-size)
uses different random streams from the 96-seed sample. It tests
ECMK07+F+R4 in 32 complete blocks of six arms on each scaffold
(384 fitted alignments). Comparisons within a row are paired.
Differences from the older table reflect sampling as well as the
fitted rate model. See the [separate matched tests](../ancestral_pair_traits/REFITS.md)
for comparisons using the same tips.

Mean absolute log near/far error against the generating value is
shown for fitted-distance bands. The final three columns are
site-conditioned decay on the second-moment N-only urn (N2).
The standard urn column uses empirical_all. Smaller values are better.

| Scaffold | Scenario | Codon | Urn | N2 | Contacts | Global | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | Rates | 0.2877 | 0.2769 | 0.2683 | 0.2744 | 0.2732 | 0.2771 |
| PEPC | Contact | 0.3736 | 0.3834 | 0.3559 | 0.3077 | 0.2887 | 0.2819 |
| PEPC | Random | 0.3715 | 0.3698 | 0.3447 | 0.3253 | 0.2815 | 0.2770 |
| PEPC | Drift | 0.5004 | 0.4992 | 0.4565 | 0.4206 | 0.3318 | 0.3313 |
| PEPC | Signal | 0.3203 | 0.2991 | 0.2860 | 0.2897 | 0.2831 | 0.2854 |
| PEPC | Contact + signal | 0.3902 | 0.3867 | 0.3539 | 0.2979 | 0.2837 | 0.2745 |
| PGK | Rates | 1.9933 | 1.9249 | 1.9261 | 1.9171 | 1.9371 | 1.9318 |
| PGK | Contact | 1.1361 | 1.1067 | 1.0944 | 1.0634 | 1.0469 | 1.0292 |
| PGK | Random | 1.2829 | 1.2719 | 1.2615 | 1.2486 | 1.2200 | 1.2119 |
| PGK | Drift | 1.6575 | 1.5905 | 1.5806 | 1.5404 | 1.5479 | 1.5248 |
| PGK | Signal | 1.5554 | 1.5031 | 1.5022 | 1.4818 | 1.4982 | 1.4896 |
| PGK | Contact + signal | 0.9916 | 0.9302 | 0.9235 | 0.8976 | 0.9226 | 0.9087 |

When contacts generated dependence, contact decay reduced error
over N2 by 0.04814 [0.01700, 0.07683] on PEPC and 0.03105
[0.00379, 0.05958] on PGK. Against global decay, adding contacts
gave 0.00682 [−0.00813, 0.02300] and 0.01765 [−0.00049, 0.03778].
The contact-minus-random interactions for the additional term
were 0.00232 [−0.00803, 0.01182] and 0.00952 [−0.00631, 0.02843].
The corresponding reductions in centered four-band RMS in the
contact scenario were 0.00182 [−0.00265, 0.00675] and 0.00302
[−0.00126, 0.00769]. Neither scaffold establishes a consistent
benefit over global decay. When only rates varied, both global
and combined decay increased error on both scaffolds.

All reconstructed bands had positive observed N and S. The minimum
N was below one in 74 of 192 PGK alignments and no PEPC alignment.
Twenty PGK contrasts using realized true endpoints were undefined.
Even using exact expectations with reconstructed counts, the PGK
contact-arm error was 1.0810. These simulations show why estimates
at low support need special care.

[Paired differences](four_driver_changes.tsv) ·
[Count diagnostics](four_support.tsv) · [Four bands](four_profiles.tsv) ·
[Accuracy](../ancestral_coupling/four_rate/accuracy.tsv) ·
[Generating-distance sensitivity](../ancestral_coupling/four_rate/generating.tsv) ·
[Recovery with the same focal sequences](../ancestral_coupling/README.md#recovery-after-four-category-reconstruction)

After the [four-category reconstruction](../ancestral_coupling/README.md)
run the following in the same environment.

```sh
python reports/ancestral_transfer/driver.py "$work/four-rates" "$work/four-driver"
python reports/ancestral_enzymes/distance_profile.py simulation "$work/four-rates" "$work/four-profiles.tsv"
```
