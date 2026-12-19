# Does attenuation help after reconstruction?

The [known-parent test](SHRINKAGE.md) found less overcorrection
after attenuating background estimates under sampled calibration
counts. It leaves out reconstruction, S estimation and the empirical
urn. Apply the frozen estimators from 5c6e4fa to the same 256 fits
as the [paired rates experiment](../ancestral_pair_traits/REFITS.md).
The single-rate site comparison and real-data outcomes are already
available. This diagnostic uses shared replicates and is exploratory.

## Comparison

* Reuse every seed, rate fit, focal split, distance, generating target
  and baseline. Use the global all-position correction and the direct
  VA and VAP adjustments as in the [unrestricted study](ALL_SITES.md).
  Include raw, the two site corrections, and both permuted controls
  alongside them. Use no gene exclusions in the weights. Compute all
  attenuation strengths from the background pairs only. Reuse the
  ordinary fixed adjustments for within-sample comparisons.
* The primary comparison is the reduction in absolute log near/far
  **error** of damped direct VAP against fixed VAP and raw, in the
  rates-only background under the four-rate model. Compare the same
  arm under a single rate. Also compare direct VAP with VA after
  attenuation, for rates and contact backgrounds. Check changes in
  the full distance profile, the absolute pooled level, N prediction
  and allocation. Include bias in the paired signal-minus-drift shift.
  Repeat using the true distances. These 16 seeds per scaffold are
  paired across fits, arms, baselines and methods. Use 5,000 paired
  bootstrap draws with RNG 82739 as in the matched experiment.
* Regenerate tips and run both CSUBST searches or reuse matching
  intermediate fits from the same trial. In either case compare
  all projected observations and expectations, distances, retained
  pairs and simulated targets against the earlier records before
  scoring. Retain all undefined estimates. A smaller false trend under
  rates alone will be considered alongside any loss of the true shift.
  Avoid combining the two scaffolds into a population estimate.

## Separating the two changes

After inspecting the real-data comparisons, attenuation of global
decay alone increased the absolute contrast on all four panels and
both baselines. Add a secondary 2 × 2 comparison on the same empirical
and reconstructed pairs. For direct VA and VAP, evaluate each of
the ordinary and attenuated global profiles at both multiplier 1
and multiplier h. Keep h fixed at the value estimated from the
attenuated background in all four combinations. This omission of one
change at a time tests dependence on the global step. It introduces
no new fitted coefficients. Assess all four bands and N and N/S scores
in the empirical panels. Use the same resampling as in each parent
study. Avoid selecting the best combination per gene.

## Reproduction

Use the [matched reconstruction study](../ancestral_pair_traits/REFITS.md#reproduction)
including the `paired` folder from the two-model comparison, the
original PDB and mmCIF inputs, and the same software and versions.
The [replay](shrink_refits.py) supports fresh refits and reuse of
intermediate files. The procedure below requires no saved fit caches.
The [evaluator](evaluate_shrink_refits.py) checks every input against
its earlier unrounded values and recovers the raw scores, distance
bands, generating targets, N totals and the invariance of conditional
allocation for all direct adjustments. During a partial run use
`--audit-available` in place of `--out` to check finished fits without
estimating effects.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_replay_scores.py"
python "$d/shrink_refits.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" \
  "$work/paired" "$work/replayed" --jobs 2
python "$d/evaluate_shrink_refits.py" "$work/replayed" "$work/paired" \
  --out "$work/replayed-summary"
```

The [resampling check](check_replay_scores.py) verifies all three
summaries for each of five metrics against direct indexing of 5,000
seed samples. The interaction compares common defined seeds across
rate fits. Count and allocation scores use the summed observed N
within each resample as denominator. A seed with zero mass is
undefined for these scores. Distance errors give each defined seed
equal weight. Positive effects always favor the candidate.

The same run also evaluates [varying slopes](../ancestral_structure/RECOVERY.md)
in a separate `varying` subdirectory. The input files and the 19
fixed and attenuated profiles per baseline are shared. The joint
replay checks all model names, alignment identities and fold counts
before resampling.

## Results

All 256 reconstructions yielded the requested predictions. In the
rates-only arm there was no reproducible advantage of attenuating
both steps after reconstruction. The table gives reductions in
absolute log near/far error for damped direct VAP with +R4 and
inferred distances. The intervals use paired seed resampling.
Here the sequence-wide term uses all available positions. This
differs from the contact-matched global term in the [paired rate
study](../ancestral_pair_traits/REFITS.md).

| Scaffold | Baseline | Against fixed VAP | Against raw |
| --- | --- | ---: | ---: |
| PEPC | Urn | 0.0431 [−0.0614, 0.1489] | 0.0186 [−0.0246, 0.0590] |
| PEPC | Codon | 0.0603 [−0.0341, 0.1539] | 0.0250 [−0.0271, 0.0724] |
| PGK | Urn | −0.0120 [−0.1150, 0.0980] | 0.0093 [−0.0326, 0.0505] |
| PGK | Codon | −0.0006 [−0.0913, 0.0989] | 0.0114 [−0.0328, 0.0560] |

With a single rate the reductions against fixed VAP were 0.0474,
0.0518, −0.0207 and −0.0060 in the same order. All their intervals
and the paired interactions with +R4 included zero. The +R4 gains
against raw in four-band error ranged from 0.0028 to 0.0081.
All four N count score changes against raw were negative with
intervals spanning zero.

There is a narrower positive result for adding P to **damped** VA.
In the PEPC contact arm the contrast error reductions with +R4
were 0.00815 [0.00281, 0.01269] for the urn and 0.01160
[0.00551, 0.01636] for codon. Using the generating distances gave
0.00860 [0.00334, 0.01253] and 0.00684 [−0.00066, 0.01345].
The PGK intervals included zero under both distance assignments.
So did every corresponding +R4 N count score interval in this arm.
Against **fixed** direct VAP, damped VAP increased the mean contrast
error by 0.069–0.103 across the four contact comparisons using
inferred distances. The benefit over damped VA alone is insufficient
to recommend this adjustment.

### Which step loses the signal?

The table shows estimated shifts in log near/far contrast from drift
to signal at +R4 with inferred distances. All columns after the target
use direct VAP. Each heading describes which part was attenuated.

| Scaffold | Baseline | Target | Neither | Direct only | Global only | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEPC | Urn | 0.350 | 0.312 | 0.317 | 0.197 | 0.202 |
| PEPC | Codon | 0.350 | 0.301 | 0.305 | 0.188 | 0.192 |
| PGK | Urn | 0.312 | 0.138 | 0.137 | 0.042 | 0.040 |
| PGK | Codon | 0.312 | 0.154 | 0.156 | 0.045 | 0.046 |

Attenuating global decay accounted for most of the reduction in
the estimated shift. Keeping the original global fit left substantial
underestimation in PGK. The `local_` and `slope_` prefixes correspond
to direct only and global only. The two-stage multiplier is
`damped_`. The [paired differences](attenuation_effects.tsv),
[mean errors and strengths](attenuation_means.tsv) and
[shifts and bias intervals](attenuation_shifts.tsv) correspond to
the three summary files in `replayed-summary` with an added
`attenuation_` prefix.
