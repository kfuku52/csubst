# Composition of the sites of matching changes

[Protocol and estimand](PROTOCOL.md) · [Fixed coefficients](weights.tsv)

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
