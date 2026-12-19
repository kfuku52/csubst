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

## Recovery on matched alignments

All 256 model fits on the 128 shared alignments passed the replay
checks. Both CSUBST baselines used the same branch pairs. The
20,480 per-seed profiles yielded [1,280 means](matched_means.tsv),
[8,112 paired comparisons](matched_effects.tsv) and
[640 shift estimates](matched_shifts.tsv). Every comparison had
16 defined seeds. The per-seed table is recreated as `genes.tsv`
in the output folder. The three archived summaries have the prefix
`matched_`.

For +R4, the change in absolute log near/far error from adding
packing to the direct predictor (`pair_VAP` vs `pair_VA`) was
small in the rates arm. There was some improvement in the contact
arm, with all four 95% paired intervals including zero. Positive
values indicate lower absolute error against the generating target.
Distances in this table use the inferred trees.

| Scaffold | Baseline | Rates | Contact |
| --- | --- | ---: | ---: |
| PEPC | Urn | −0.0055 [−0.0266, 0.0154] | 0.0124 [−0.0075, 0.0306] |
| PEPC | Codon | −0.0116 [−0.0301, 0.0080] | 0.0083 [−0.0100, 0.0263] |
| PGK | Urn | 0.0001 [−0.0157, 0.0159] | 0.0083 [−0.0066, 0.0231] |
| PGK | Codon | −0.0043 [−0.0209, 0.0121] | 0.0032 [−0.0129, 0.0189] |

All eight corresponding intervals for four-band error and all
eight interactions for near/far error between +R4 and a single
rate included zero. The same was true for VAP versus VAS with
direct weights at +R4. Sorting by generating distances changed
the sign of both PEPC contact estimates to −0.0032 (urn) and
−0.0072 (codon). Direct N count scores declined in all eight
settings in the table. Seven of their intervals included zero.

In contrast, using **site** weights improved conditional allocation
versus VA in all eight settings. In the rates arm the average gains
per observed N were 0.0494 and 0.0583 in PEPC (urn and codon) and
0.1019 and 0.1158 in PGK. In the contact arm the corresponding
gains were 0.0349, 0.0435, 0.0791 and 0.0934. Relative to single-rate
fits, +R4 reduced each allocation gain by 0.0646–0.0658 under
codon and 0.00077–0.00093 under the urn. The generator assigns
rates in spatial order in both arms. This comparison cannot attribute
an allocation gain specifically to dependence between neighboring
residues.

### Focal excess with identical focal sequences

The two arms use the same realized focal tips. Their background
sequences differ. The table gives the estimated mean shift between
signal and drift in the log near/far ratio under +R4. The interval
in the last column is for direct VAP minus its target. Inferred
band membership can differ between arms.

| Scaffold | Baseline | Target | Raw | Global | Direct VA | Direct VAP | Bias interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | Urn | 0.350 | 0.031 | 0.284 | 0.284 | 0.282 | [−0.112, −0.023] |
| PEPC | Codon | 0.350 | 0.031 | 0.273 | 0.274 | 0.271 | [−0.122, −0.033] |
| PGK | Urn | 0.312 | 0.020 | 0.116 | 0.116 | 0.116 | [−0.318, −0.060] |
| PGK | Codon | 0.312 | 0.029 | 0.143 | 0.142 | 0.141 | [−0.292, −0.031] |

Global decay accounted for most of the recovered change. Adding P
had little effect. The estimated shifts remained smaller than the
targets even using the generating distances. In that order, direct
VAP recovered 0.271 and 0.259 against 0.351 in PEPC, and 0.141 and
0.165 against 0.318 in PGK. These results concern the change between
backgrounds. They do not establish unbiased levels or generalization
to other protein families.
