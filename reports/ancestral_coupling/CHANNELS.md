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
