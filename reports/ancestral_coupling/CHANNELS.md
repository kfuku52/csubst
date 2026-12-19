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
