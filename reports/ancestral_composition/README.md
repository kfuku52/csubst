# Composition of the sites of matching changes

[Protocol and estimand](PROTOCOL.md) · [Fixed coefficients](weights.tsv)

[全体の結論](../ancestral_structure/README.md) · [手元のデータでの比較](FOCAL.md)

This comparison asks whether the uneven distribution of matches among sites
can also explain some of the interbranch distance pattern. Its reference is
the site-conditioned [global divergence fit](../ancestral_enzymes/STANDARD.md).
The model changes the distribution of expected N among sites and pairs
within a test fold. It leaves the pooled N and S expectations there intact.
In particular, for a single specified set of pairs the pooled ωC is
**identical** before and after this step.

We used [37 mammalian enzymes](../ancestral_enzymes/README.md),
[17 of the same genes in other vertebrates](../ancestral_taxa/README.md)
and [30 other mammalian proteins](../ancestral_replication/README.md).
All probabilities, including the synonymous channel, are computed before
rounding CSUBST output. Sister pairs are excluded. All models use the
same sites with usable mirrored offsets. The nonstructural controls also
use this mask, so this comparison isolates the value of the predictors
given the structure coverage. Focal clades are excluded from training
the global coefficient and all site summaries. As elsewhere, the alignment
contributes to the ancestral posteriors and the ordinary empirical_all
urn uses all branches. These are conditional predictions.

## Fitted coefficients

V is variability at the site, A the average at positions one or two
codons away, and P the negative weighted contact number. Larger P means
a more exposed site by this measure. These three features are centered
percentile ranks. Their coefficients increase expected matches at
variable, loosely packed sites. The P coefficient varied between
0.881 and 0.977 for the urn and between 0.871 and 1.012 for codon across
the fits of VAP. V reached its upper bound every time. The table gives
the weights computed on all 37 proteins before testing on new proteins.

| Baseline | V | A | P |
| --- | ---: | ---: | ---: |
| empirical_all | 1.3863 | 0.3572 | 0.9199 |
| Codon | 1.3863 | 0.3309 | 0.9422 |

There are 684 fits, nine feature sets times two baselines times 38 training
sets. The maximum projected gradient residual was 2.71 × 10⁻⁸ or less.
The `training_gain` column in the weights includes the penalty. Test scores
are unpenalized. `heldout=none` is the fixed fit for new proteins. For the
other two panels we excluded the corresponding gene from the weights.
The 30 new proteins do not participate in coefficient estimation.

## Held-out predictions

Adding P to VA helped locate matches. Improvements in the distance
contrast were much less consistent. Each entry below compares VAP
with VA and favors VAP when positive. The first two scores are changes
in log score per observed N match, averaged equally over genes. The
last column is the reduction in the mean absolute log ratio of ωC in
the nearest and farthest quartiles. Brackets give paired 95% bootstrap
intervals from 10,000 resamples of whole genes. The nonmammalian panel
shares gene identities with the first panel.

| Panel and baseline | Site allocation | N per pair | Near/far |
| --- | ---: | ---: | ---: |
| 37 enzymes, urn | 0.02695 [0.01055, 0.04299] | 0.00067 [0.00029, 0.00110] | 0.00456 [0.00083, 0.00828] |
| 37 enzymes, codon | 0.02877 [0.00938, 0.04821] | 0.00043 [0.00022, 0.00068] | 0.00090 [−0.00114, 0.00303] |
| 17 other vertebrate samples, urn | 0.03425 [0.02016, 0.04985] | 0.00093 [0.00037, 0.00159] | 0.00449 [−0.00082, 0.00978] |
| 17 other vertebrate samples, codon | 0.05615 [0.03622, 0.07647] | 0.00041 [−0.00027, 0.00102] | 0.00264 [−0.00023, 0.00547] |
| 30 additional proteins, urn | 0.03999 [0.01878, 0.06250] | 0.00059 [0.00010, 0.00114] | 0.00323 [−0.00054, 0.00684] |
| 30 additional proteins, codon | 0.04255 [0.01947, 0.06824] | 0.00029 [−0.00002, 0.00062] | 0.00049 [−0.00135, 0.00230] |

Of the 30 new proteins, allocation improved in 22 for the urn and 21
for codon. The mean gains over the permuted VAS control were 0.04031
and 0.04406 respectively. Adding the mirrored 8 Å predictor Z to VAP
gave only 0.00011 [−0.00177, 0.00203] and 0.00098 [−0.00045, 0.00246]
in allocation and a mean count change of −0.00003 in both cases.

Using the urn, the near/far contrast decreased from 0.45226 with
global decay to 0.44548 with VA and 0.44225 with VAP. The additional
change from P favored VAP in 22 genes. For codon the values were
0.45253, 0.44608 and 0.44559 with 15 improvements from P. The N/S
score change from P was 0.00051 [0.00005, 0.00104] and 0.00023
[−0.00031, 0.00076]. The corresponding reductions in four-band RMS
were 0.00087 [−0.00033, 0.00207] and 0.00052 [0.00004, 0.00099].
Of the two endpoints requested together in the protocol, only N
prediction under the urn showed a consistently positive change on
the new proteins. The large number of related comparisons also
limits interpretation of individual intervals.

Omitting the flagged fit for DDX39B gave allocation gains of 0.04017
and 0.04219 and near/far reductions of 0.00335 and 0.00051. Removing
the structural mask and allowing stronger effects of variability
[reduced the incremental allocation gain](ALL_SITES.md). The
[repeated position controls](PLACEMENT.md) use that second design.

## Reproduction

Follow the [input and refit instructions](../ancestral_replication/README.md)
and the [conditional analysis](../ancestral_replication/CONDITIONAL.md) to
obtain the fitted trees and reference scores. Use CSUBST 1.19.14 from
b058daa and the report scripts in this checkout. Calculations used Python
3.12.15, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1 on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_learning.py"
python "$d/compose.py" "$work/fits" "$work/comp-train"
python "$d/learn.py" "$work/comp-train" "$work/weights.tsv"
for panel in enzymes taxa replication
do
  case "$panel" in
    enzymes) root="$work/fits" ;;
    taxa) root="$work/other-fits" ;;
    replication) root="$work/replica-fits" ;;
  esac
  python "$d/predict_composition.py" "$panel" "$root" "$work/c-$panel" \
    "$d/weights.tsv" "$work/comp-$panel"
  python "$d/evaluate_composition.py" "$panel" "$work/comp-$panel" \
    "$work/comp-summary-$panel" --quality "reports/ancestral_$panel/quality.tsv"
done
```

The saved weights are the reference for evaluation. Numerical optimizers on
different systems may vary slightly. [check_learning.py](check_learning.py)
compares the compressed objective and derivatives with a direct calculation
using every pair and site. It checks the optimum independently with SLSQP,
tests omission of an entire gene by perturbation, recovers known parameters
and compares vectorized bootstrap summaries with [the earlier paired
calculation](../ancestral_enzymes/scores.py). The prediction step also
compares the global and fixed −4 predictions with the earlier fold
normalization, verifies the pooled masses and reconciles changes in the
joint score with separate allocation and pair scores.

[Wider and piecewise-linear variability controls](RELAXED.md)

[Conditional error with known and missing rates](ORACLE.md)

[Site and pair shrinkage](ADAPTIVE.md) · [Finite observations](SAMPLING.md)

[Reconstruction and recovery of a genuine signal](REFITS.md)

## Combining the empirical comparisons

After running the primary, [wider](RELAXED.md), [adaptive](ADAPTIVE.md)
and [direct](../ancestral_pair_traits/README.md) evaluations above,
combine the compact estimates with the following command.

```sh
python reports/ancestral_composition/collate.py "$work" "$work/compact"
```

The archived results comprise [4,704 predictions](genes.tsv),
[1,740 paired comparisons](contrasts.tsv), [background strengths](strengths.tsv)
and [comparisons excluding flagged fits](sensitivity.tsv).

[collate.py](collate.py) checks the shared references, requires every
gene and model and recovers the mean differences and counts from the
rounded per-gene records. Names prefixed with `pair_` are predictions of
totals alone. Their allocation score relative to the original global
profile is zero. In the combined table `fixed` is always the mirrored
background predictor, and VAP is always the original site model. The
direct study's control using VAP totals is identified with VAP on the
four metrics it compares. `none` denotes the global-decay reference
throughout this table. The [all-site check](ALL_SITES.md) uses eligibility
based on observed parents alone.
