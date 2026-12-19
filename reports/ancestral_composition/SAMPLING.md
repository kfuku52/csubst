# Finite observations on the background branches

The adaptive strengths in the [conditional comparison](ADAPTIVE.md) can
use the exact expected number of N matches on all background pairs.
With the 17 nonmammalian families the fitted pair strength u frequently
reached one of its endpoints. Measure the effect of replacing the
background expectation by actual N matches. Specify the comparison before
running it.

## Design

Use the same ancestral draws, assignments, true rates, pairs, exclusions
and frozen models as in the [known-rate experiment](ORACLE.md).
Draw each terminal endpoint **once per branch and site** under the true
independent law. Reuse the endpoint for all pairs involving that branch,
including pairs sharing a parent. Preserve the dependence between pairs.
Count a match when both endpoints differ in amino acid from their
respective parents and have the same derived amino acid. Verify counts
against the earlier independent generator on terminal focal pairs but
use focal **expectations** for evaluation to isolate background noise.

* Fit all three coefficients (global decay, t and u) to the sampled
  background. Retain the fixed, global, joint and split comparisons
  for both rate assignments. Use a zero shift for uninformative data.
  Compare exactly the same sample of 64 draws per protein to the
  conditional run. The other settings remain unchanged.
* Isolate shrinkage error with a control that fixes only the global
  slope to the one estimated with the exact background. This isolates
  sampling in t and u. In both conditions keep the true site effects
  of terminal codon changes unspecified, partially specified or exact
  in the same way as before.
* Record the number of background matches, use of boundary weights
  and changes in expected N count and allocation score and absolute
  log near/far error. Bootstrap whole simulations in pairs with 5,000
  draws and seed 71413. A higher score against the estimated global
  fit can reflect deterioration of that reference. For direct
  comparison report absolute error against the conditional truth and
  expected log losses (Poisson divergence per expected N) for pair
  totals and site-by-pair cells relative to the truth.
* Use PEPC and PGK as two distinct amounts of information. This
  experiment isolates one kind of noise while conditioning on correct
  ancestral states and S counts. It does not simulate the error in
  fitting a phylogeny or inferring ancestral posteriors.

## Results

[Numbers of background matches](sampling_sizes.tsv) · [Means](sampling_means.tsv) ·
[Boundary counts](sampling_limits.tsv) · [Paired comparisons](sampling_effects.tsv)

With observed background matches, the near/far gain from adding P to
split VA had intervals spanning zero in **all six** comparisons using
the original assignment of classes. There were on average 210.92
matches across 1,030 PEPC training pairs and 23.69 across 206 PGK
training pairs. Reusing a branch does not create independent evidence.

Mean absolute log near/far error on 64 new endpoint samples per scaffold
is shown below. In the first three numeric columns all parameters that
are fitted within a replicate, including global decay, use sampled
matches. The last column for split VAP uses the exact background only
for that global slope. No change to the input tree or S channel is
needed to see the effect of finite samples.

| Scaffold | Rates | Global | Fixed VAP | Split VAP | Split VAP with exact global fit |
| --- | --- | ---: | ---: | ---: | ---: |
| PEPC | Omitted | 0.09765 | 0.06245 | 0.09232 | 0.07252 |
| PEPC | Partial | 0.06110 | 0.08372 | 0.07007 | 0.02601 |
| PEPC | Exact | 0.05561 | 0.10996 | 0.05659 | 0.00107 |
| PGK | Omitted | 0.12420 | 0.11617 | 0.13228 | 0.04030 |
| PGK | Partial | 0.11409 | 0.14420 | 0.12413 | 0.02208 |
| PGK | Exact | 0.11096 | 0.15913 | 0.11670 | 0.00786 |

At the true rates the ideal global slope is zero. Estimates could only
move upward with noise, averaging 0.407 for PEPC and 1.440 for PGK.
Even with the correct rates, t was positive in 29/64 and 32/64 trials,
respectively. On the partial-rate PGK experiment u took its lower
limit in 36 draws and its upper limit in another 24. The adaptive fit
mitigates some damage from imposing fixed coefficients, yet the
near-zero error of the ideal experiment does not transfer to noisy
training data. With omitted rates the adaptive pair update also gives
up part of the benefit from fixed reweighting.

## Reproduction

Use the [same environment](README.md#reproduction), PEPC and PGK
coordinate files, and [adaptive reference](ADAPTIVE.md) on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/sampling.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" "$work/sampled.tsv"
python "$d/evaluate_sampling.py" "$work/sampled.tsv" "$work/adaptive.tsv" "$work/sampled-summary"
```

Run all three scripts including the earlier conditional reference with
`--pilot` and different paths to use two disjoint seeds per protein.
The [simulation](sampling.py) checks each terminal state against an
independent traversal, checks the focal counts and enforces identical
sampled totals across the two assignments. Every score difference
agreed with the difference of Poisson divergences to numerical precision.
The [summarizer](evaluate_sampling.py) checks all 23,040 settings, the
exact-training reference, the fixed global control and the equivalence
of the within-pair allocation. It resamples entire matched replicates.
