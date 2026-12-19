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
