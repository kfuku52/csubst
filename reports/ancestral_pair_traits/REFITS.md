# Paired rate-model check for packing and direct count corrections

The [finite-sampling study](../ancestral_composition/SAMPLING.md) suggests
that noise in global decay can hide improvements in site prediction.
The [reconstruction experiment](../ancestral_composition/REFITS.md)
uses a single-rate model and tests site prediction. Compare the same
terminal samples with and without the four fitted rate categories,
including the [direct pair model](PROTOCOL.md). Specify the subset,
comparisons and analysis before summarizing those single-rate runs
or assessing the additional 30 proteins.

## Design

* Use the first 16 seeds per scaffold of the 24-seed reconstruction
  experiment (810001–810016 and 820001–820016). Retain the rates,
  contact, drift and signal arms. These represent independent site
  rates, background dependence on contact neighbors, background
  inheritance and focal excess. The last two have identical focal tips
  within a seed. Fit ECMK07+F+R4 and ECMK07+F and run both CSUBST
  references on each of the 128 alignments. Verify the common inputs
  and the single-rate reconstruction against the previous run. These
  repeats are technical checks, not additional independent replicates.
* Use the same sister exclusion, unrounded counts and fixed focal
  branches. Compare the unadjusted profile and global decay. Starting
  from **each** reference separately, calculate VA, VAP and VAS from
  the [site weights](../ancestral_composition/weights.tsv) and the
  [pair weights](weights.tsv) fitted on 37 other genes. For the
  original global reference also compute joint and split shrinkage
  as in the earlier reconstruction study. Applying coefficients to
  the raw profile is a sensitivity check for dependence on the global
  step, as the weights were fitted after this step.
* For each protein and count baseline, measure absolute error in log
  near/far ωC and centered error in all four bands against the known
  generating target. Group by inferred distances and repeat using
  the true distances. Check the change in N count score and the
  conditional site score where applicable. Preserve all undefined
  results. Bootstrap 5,000 paired draws of seeds using RNG seed 82739,
  pairing across the two fitted models and across all estimators.
* The primary comparisons use +R4 and the global reference. Compare
  VAP minus VA with both kinds of weights, and compare VAP to VAS,
  its reference, and the other kind of VAP. Assess the change in
  the VAP advantage relative to VA between single-rate and +R4
  fits. Use rates as the primary null and contact to check specificity.
  For drift and signal quantify bias of the inferred shift relative
  to the generating shift as well as error for each arm. Examine
  whether any change is driven by fitting global decay. A null
  improvement alone will not justify applying a correction.
* The same two scaffolds, structural mappings and sequence generator
  as earlier limit generalization. The +R4 fit models site-specific
  rate variation differently from the generator's multipliers on
  nonsynonymous transitions. It is not an oracle.

## Reproduction

Use the [same software and coordinates](../ancestral_composition/REFITS.md#reproduction)
on macOS arm64 with CSUBST 1.19.14, Python 3.12.15, IQ-TREE 3.1.4,
Biopython 1.89, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. Retain the
single-rate output folder from that study. For the optional pilot
use the two earlier [pilot directories](../ancestral_transfer/README.md)
with retained fits. The main comparison uses only the two coordinates,
repository inputs and the independent single-rate output for verification.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_pair_traits
python "$d/check_matched.py"
python "$d/matched_refits.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" \
  "$work/paired-pilot" --pilot "$work/pilot1" "$work/r4-pilot"
python "$d/matched_refits.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" \
  "$work/paired" --jobs 4
python "$d/evaluate_matched.py" "$work/paired" "$work/sites-main" "$work/paired-summary"
```

[Eight independent pilot replays](matched_refits.py) on PEPC and PGK
matched the original site estimator on 55 common arrays each, including
the +R4 comparisons. [The numerical checks](check_matched.py) compare
144 pair predictions against explicit sums, perturb the held-out
responses and cover zero observations, empty expectations and missing
structure. Direct seed resampling checks the paired interaction with
different missing replicates for each fit. Use `--resume` only for
the same data, parameters, software and numerical source.

[The evaluator](evaluate_matched.py) checks the alignment hashes,
observed simulated events, generating counts and identities of the
pairs between fits, and all common arrays in the repeated single-rate
run. For each comparison, count and allocation changes are normalized
per observed N, aggregating across whole resampled replicates. Allocation
gains use the same starting profile in both methods. Only the count
score is compared between global and raw. The interaction uses the
intersection of defined replicates and the same bootstrap draws across
fits. A positive interaction means that the gain is larger for +R4.
