# Which count channel drives the near/far contrast?

The contact models so far change expected N matches. All matched comparisons
keep S fixed. A reduction in the distance trend of ωC might therefore reflect
better N estimates or a change that offsets the S trend. To distinguish
these explanations, add a descriptive decomposition before reading the
37-gene or reconstructed simulation summaries. The existing primary
comparisons and targets stay unchanged.

For each sample and method first sum observed and expected matches in
each quartile of parent distance, keeping ties together. Write

    N = log(OCN₁ / ECN₁) − log(OCN₄ / ECN₄)
    S = log(OCS₁ / ECS₁) − log(OCS₄ / ECS₄)
    C = N − S = log(ωC₁ / ωC₄)

Evaluate C, N and S together on complete near and far measurements.
Leave a zero component undefined for this log comparison and report
exclusions. Record which bins have any of their four sums below one.
For simulated alignments with target contrast T the generating change
is entirely in N. Thus the signed discrepancies are N − T and S.
For real data use T = 0 only as a reference for describing distance
trends. A real N or S contrast can reflect biology. A change towards
zero does not establish a reduction in biological error.

* Summarize the signed and absolute discrepancies, root mean squares
  and the exact identity
  mean((C − T)²) = mean((N − T)²) + mean(S²) − 2 mean((N − T) S).
  The cross product includes bias. Do not assume the two estimates
  are independent.
* For each fixed S reference, compare contact to unadjusted and to
  global context. For the site-conditioned decay also compare global
  plus contact to global. Classify cases where the absolute C discrepancy
  is smaller but the absolute N discrepancy is larger. Give the mean
  paired reductions, with percentile intervals from 5,000 common
  whole-gene or whole-seed resamples. Show both counts of valid comparisons
  and directional counts. Ties include differences at roundoff scale
  (absolute difference ≤ 1e−12 in log units for the directional counts).
* On real data include the two development proteins separately. Check
  all eligible pairs and terminal pairs, and give the bins' raw count
  sums. On simulated data check both fitted and generating distances.
  Only the simulated data have known targets. Apply the same channel
  definitions to the direct simulated endpoints and oracle expectations.
* Use the same holdouts and seeds as in the primary analyses. These are
  supplementary diagnostics of those fits. No recalibration or selection
  depends on a channel result. Branch pairs are never treated as
  independent samples.

## Findings on the development genes

[Full band sums and signed contrasts](development_channels.tsv) use
the original held-out predictions. In PGK, the site-conditioned contact
model almost removes the N trend of the N-only urn while leaving most
of the ωC trend. S contributes −0.296 to the signed S contrast, which
enters C with the opposite sign. In PEPC, the same urn has little S
trend, whereas the codon baseline has little N trend. Moving N further
down in the PEPC codon model makes the ωC contrast more negative.

| Protein | Expectation | N before | N with contact decay | S | C before | C with contact decay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEPC | N-only urn | 0.475 | 0.338 | −0.022 | 0.497 | 0.360 |
| PGK | N-only urn | 0.085 | 0.005 | −0.296 | 0.381 | 0.301 |
| PEPC | Codon | 0.018 | −0.023 | 0.219 | −0.201 | −0.242 |
| PGK | Codon | 0.275 | 0.219 | −0.293 | 0.568 | 0.513 |

These are natural log contrasts, with a zero reference for description.
They give no biological labels for the N or S channels. The commands
use the [same controls and real-data directories](README.md) and the
[single-rate](../ancestral_transfer/README.md) and four-rate panels.

```sh
python reports/ancestral_coupling/check_channels.py
python reports/ancestral_coupling/channels.py "$work/controls" "$work/control-channels" --coupled "$work/gene-controls" --controls
python reports/ancestral_coupling/channels.py "$work/predictions" "$work/enzyme-channels" --coupled "$work/coupled"
python reports/ancestral_coupling/channels.py "$work/main" "$work/main-channels"
python reports/ancestral_coupling/channels.py "$work/four-rates" "$work/four-channels"
```

The script checks that every complete N minus S decomposition equals the
direct four-count result. It writes the four totals in each band, summary
statistics and paired reductions. In the per-unit counts file the N and
ωC columns subtract the generating log contrast for simulations.

## Mammalian enzymes

[Quartile counts](panel_counts.tsv) · [Component summaries](panel_channels.tsv) ·
[Paired reductions](panel_reductions.tsv)

These are mean signed log contrasts for uncorrected expectations in
144,039 pairs across all 37 proteins, including sisters. S was held
constant within each set of adjustments. The empirical_all row uses
the ordinary urn. The N-only and second-moment rows use background
branches for the N rates.

| Model | N | S | C | Mean absolute C |
| --- | ---: | ---: | ---: | ---: |
| Empirical_all | +0.53384 | +0.07494 | +0.45890 | 0.47489 |
| N only | +0.44279 | +0.07494 | +0.36785 | 0.42652 |
| N second moment | +0.48595 | +0.07494 | +0.41101 | 0.46016 |
| Codon | +0.41864 | +0.11401 | +0.30462 | 0.37979 |

With N-only rates, contact decay reduced absolute N by an average
0.02416 [0.00810, 0.04044] and absolute C by 0.02764 [0.01150,
0.04383]. Both shrank for 27 genes. In three cases C decreased
in magnitude as N increased in magnitude. Adding contacts on top
of global decay reduced the magnitudes by 0.00486 and 0.00596.
The comparable decreases in the codon model were 0.01313 and 0.00849.
The direction of change in N often agreed with C, but the sizes of
these improvements depend on the S reference.

## Single-rate simulations

[Component errors](single_channels.tsv) · [Paired reductions](single_reductions.tsv)

In the [contact arm](../ancestral_transfer/README.md) the fitted-distance
mean absolute N error on PEPC was 0.2819 for the N second moment, 0.2493
with contacts and 0.2558 with global decay. The corresponding errors
of C were 0.3533, 0.2994 and 0.2805. Here the rankings of the two
corrections change with the outcome. Contacts reduced N error by
0.00645 [−0.01474, 0.02837] relative to global decay while increasing C
error by 0.01892 [−0.00216, 0.03934]. Neither comparison resolved a
difference. Fourteen of the 96 seeds had lower C error and higher N
error with contacts than without the correction. In PGK this happened
in nine seeds. PGK mean N error increased by 0.01210 with contacts,
even as mean C error fell by 0.00234.

## Four-category simulations

[Component errors](four_rate/channels.tsv) · [Paired reductions](four_rate/reductions.tsv)

There are 32 complete seeds per scaffold in the [independent
four-category comparison](README.md#recovery-after-four-category-reconstruction).
For the contact arm and fitted distances, the table shows mean absolute
log near/far errors. All three methods start from the second-moment
N-only urn. The S component remains fixed within each scaffold.

| Scaffold | N adjustment | N | S | C |
| --- | --- | ---: | ---: | ---: |
| PEPC | None | 0.27358 | 0.15082 | 0.35588 |
| PEPC | Contact decay | 0.24390 | 0.15082 | 0.30773 |
| PEPC | Global decay | 0.21957 | 0.15082 | 0.28870 |
| PGK | None | 0.95067 | 0.38131 | 1.09441 |
| PGK | Contact decay | 0.93232 | 0.38131 | 1.06337 |
| PGK | Global decay | 0.91820 | 0.38131 | 1.04688 |

Relative to no adjustment, both N and C errors decreased under contact
decay in 20 PEPC and 13 PGK seeds. C improved while N got worse in
four and five seeds respectively. Relative to global decay, the mean
reductions in N were −0.02432 [−0.05949, 0.01119] and −0.01412
[−0.06165, 0.03162]. For C they were −0.01903 [−0.05274, 0.01302]
and −0.01648 [−0.06643, 0.03147]. A benefit over the unadjusted
expectation does not establish a spatial explanation. The intervals
here use the channel analysis resampling stream. Small differences
from the driver analysis reflect separate bootstrap draws.
