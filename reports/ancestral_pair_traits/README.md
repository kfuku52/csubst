# Predicting branch-pair counts from expected site properties

[Protocol](PROTOCOL.md) · [Coefficients](weights.tsv) ·
[Matched reconstructions](REFITS.md) · [Research command](../ancestral_coupling/USAGE.md#predicting-the-number-of-matches-directly)

The [site model](../ancestral_composition/README.md) can increase a
pair's expectation only through its prediction at individual sites.
This alternative adjusts the **total** N expectation on each pair.
The predictors are the mean properties of sites where a match is
expected under the starting model. They can be computed before seeing
the focal match counts. The total over the selected set is fixed, so
only comparisons within that set can change.

V and A measure training variability at the site and along the sequence.
P is negative weighted contact number, so high P is associated with
looser packing. S is its permutation. The control VA uses the same mask
of eligible sites as VAP. The [all-position comparison](../ancestral_composition/ALL_SITES.md)
also removes structural information from the eligibility rules.

## Fitted weights

The original estimates for a protein outside the 37-gene training set
are below. Inputs to these linear combinations are expected **centered
ranks** under the baseline's within-pair distribution. The scale of
variation among these means is smaller than that among single sites.
The two studies' coefficient magnitudes are therefore not directly
comparable.

| Count baseline | Predictors | V | A | P | S |
| --- | --- | ---: | ---: | ---: | ---: |
| empirical_all | VA | 4.6052 | 1.5030 | 0 | 0 |
| empirical_all | VAP | 4.5778 | 0.6756 | 2.7662 | 0 |
| empirical_all | VAS | 4.6052 | 1.4773 | 0 | −0.3646 |
| Codon | VA | 4.6052 | −0.1507 | 0 | 0 |
| Codon | VAP | 4.5348 | −0.4004 | 2.5015 | 0 |
| Codon | VAS | 4.6052 | −0.1501 | 0 | −0.1531 |

Of 38 VAP fits per baseline, V reached the log(100) upper bound 17
times for the urn and 12 times for codon. Both VA fits on all proteins
also reached the bound, limiting the interpretation of modest incremental
changes. The ranges of P were 2.385–3.065 and 2.068–2.749 respectively.
Across all 380 fits the maximum projected gradient residual was below
3.23 × 10⁻¹⁰.

## Reproduction

Use the input fits, conditional references and environment in the
[site study](../ancestral_composition/README.md#reproduction), including
its original per-panel evaluation. Calculations used CSUBST 1.19.14
from b058daa, Python 3.12.15, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1
and Biopython 1.89 on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_pair_traits
python "$d/check_traits.py"
python "$d/traits.py" enzymes "$work/fits" "$work/traits-enzymes"
python "$d/learn_traits.py" "$work/traits-enzymes" "$work/traits-weights.tsv"
python "$d/traits.py" taxa "$work/other-fits" "$work/traits-taxa"
python "$d/traits.py" replication "$work/replica-fits" "$work/traits-replication"
for panel in enzymes taxa replication
do
  python "$d/evaluate_traits.py" "$panel" "$work/traits-$panel" "$d/weights.tsv" \
    "$work/comp-summary-$panel/genes.tsv" "$work/traits-summary-$panel" \
    --quality "reports/ancestral_$panel/quality.tsv"
done
```

The [numerical tests](check_traits.py) check derivatives by central
differences, independent optima on 25 unpadded examples, empty pairs
and invariance to fold-wide constants. The [evaluation](evaluate_traits.py)
recomputes both the global scores and the original site VAP totals and
checks them against the earlier estimates. For the 17 nonmammalian
genes it uses the weight vector excluding the corresponding gene from
the mammalian panel. All new proteins use the fixed full-panel vector.

## Does a direct fit improve ωC?

The [combined comparisons](../ancestral_composition/contrasts.tsv)
use the prefix `pair_` for these predictions. Positive effects mean
higher held-out N log score per observed N match or a reduction in
absolute log near/far contrast. The table compares VAP with VA at
the same structural coverage. Intervals resample genes.

| Panel | Baseline | N per pair | Near/far |
| --- | --- | ---: | ---: |
| 37 mammalian enzymes | Urn | 0.00087 [0.00012, 0.00166] | 0.00584 [−0.00441, 0.01570] |
| 37 mammalian enzymes | Codon | 0.00059 [0.00014, 0.00106] | 0.00124 [−0.00375, 0.00638] |
| 17 nonmammalian enzymes | Urn | 0.00131 [0.00005, 0.00276] | 0.00605 [−0.00890, 0.02136] |
| 17 nonmammalian enzymes | Codon | 0.00049 [−0.00101, 0.00176] | 0.00488 [−0.00257, 0.01235] |
| 30 additional proteins | Urn | 0.00083 [−0.00024, 0.00202] | 0.00344 [−0.00601, 0.01302] |
| 30 additional proteins | Codon | 0.00050 [−0.00017, 0.00123] | 0.00065 [−0.00432, 0.00538] |

Compared to global decay alone, VAP reduced the contrast on the new
proteins by 0.02384 under the urn and 0.01899 under codon. VA already
gave reductions of 0.02040 and 0.01834. Against the shuffled VAS
predictor, VAP gained 0.00293 [−0.00676, 0.01247] and 0.00066
[−0.00423, 0.00534]. The N/S scores against VA improved in 15 and
20 genes but the paired intervals included zero. The reduction of
four-band log RMS was 0.00138 [−0.00205, 0.00472] and 0.00114
[−0.00004, 0.00230]. Direct prediction of the totals leaves little
evidence of a reproducible structural effect on the distance trend.

See the [all-position comparison](../ancestral_composition/ALL_SITES.md)
for the version with no structural coverage restriction on VA, and
the [paired reconstruction experiment](REFITS.md) for known targets.
