# Held-out proteins in nonmammalian vertebrates

[Prespecified test](PROTOCOL.md) · [All 30 decisions](manifest.tsv) ·
[Sequence inclusion matrix](taxa.tsv)

Eight of the 30 proteins have at least 20 qualifying sequences outside
the mammalian subtree. The retained alignments contain 21–35 taxa
and 318–493 codons. The union contains all 38 eligible species. Each
analysis uses the same alignment columns and the same human reference
structure as the corresponding mammalian alignment. Both gene symbols
and reference sequences differ from the 37-gene coefficient training
set. These small, relatively conserved families do not represent all
aligned proteins.

The [independent parser](check_outside.py) reads the original and pruned
trees, checks sequence identifiers and the taxon matrix, translates
every included sequence and verifies human identity thresholds. It
also checks the input hashes of the carried-over coordinates, verifies
that the structure files and maps are unchanged, and excludes mammalian
tips and training genes. Repeating selection with the locked inputs
reproduced all 34 new files and all 70 files in the original 17-gene
test exactly.

## Reproduction

Use the [additional protein selection](../README.md#recreating-the-sample)
to populate the original cache and 30 mammalian source directories.
The reference run used CSUBST 1.19.14 at b058daa, Python 3.12.15,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Biopython 1.89, ETE 4.4.0
and IQ-TREE 3.1.4 on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_replication/nonmammals
python reports/ancestral_taxa/select_taxa.py "$work/raw" "$work/replica-panel" "$work/outside" --replication
python "$d/check_outside.py" "$work/raw/hg38.100way.nh" "$work/replica-panel" "$work/outside"
python reports/ancestral_taxa/refit_taxa.py "$work/outside" "$work/outside-fits" --nonmammal-replication
python "$d/compare_outside.py" "$work/outside-fits" "$work/outside-summary"
python reports/ancestral_enzymes/fit_quality.py "$work/outside-fits" "$work/outside-safe" \
  --panel outside --safe-refit "$work/outside"
python reports/ancestral_enzymes/check_marginals.py "$work/outside-fits" --gene DDX39B
```

## Results

The eight fits gave 7,148 non-sister branch pairs with clade assignments.
All comparisons had eight defined gene contrasts. The entries are
equal-gene means of |ln(ωC near / ωC far)|. The last column measures
the improvement from adding packing P to the direct sequence predictor
VA, with a paired gene interval. Both predictions use all positions
with available parents. A positive value indicates improvement.

| Baseline | Raw | Global | Direct VA | Direct VAP | Gain from P [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Urn | 3.0091 | 2.6877 | 2.5890 | 2.5900 | −0.0010 [−0.0149, 0.0127] |
| Codon | 3.3743 | 3.0132 | 2.9014 | 2.8933 | 0.0081 [−0.0047, 0.0202] |

The primary comparison improved in three genes under the urn. Against
permuted packing the mean improvement was −0.0010 [−0.0171, 0.0148].
The urn count score changed by 0.00137 [−0.00073, 0.00364] per
observed N match. For codon, packing improved the four-band RMS by
0.00307 [0.00014, 0.00633] and conditional N/S score by 0.00188
[0.00017, 0.00379]. These exploratory effects are small relative to
the residual distance dependence. ASB7 and EIF2S3 have exceptionally
low far-band raw ωC under the urn, 0.0094 and 0.0043. The small panel
and the sensitivity of ratios to sparse observations limit inference.

When applied to sites, P improved allocation over VA by 0.0224
[0.0029, 0.0416] under the urn and 0.0394 [0.0125, 0.0715] under
codon. The corresponding changes in near/far stability were −0.0002
and 0.0022, both intervals including zero. These results separate
information about the sites of matches from their expected numbers.

The [original contact correction](../../ancestral_enzymes/SLOPES.md)
gave an apparent improvement over the matched-coverage global decay
of 0.0526 under the urn and 0.0335 under codon. Two copies of the
global predictor gave larger gains of 0.1141 and 0.1258. With the
same total slope bound, adding contacts gave 0.0099 [−0.0162, 0.0454]
and −0.0106 [−0.0407, 0.0284]. The separate upper bounds can therefore
explain the apparent gain without residue contacts.

### Numerical checks

The [fit audit](quality.tsv) and replay verified 10,190 pairs, including
440 with intentionally masked root-child expectations. RABGGTB and
FSCN1 had one and five all-gap or ambiguous sites. All 8,132 marginal
probability rows for DDX39B had nonfinite entries, with 19 underflow
warnings after the best score. A [safe likelihood rerun](safe.tsv)
retained this issue. The likelihood, tree length, pair distances and
four count tables for both models agreed at the reported precision.
Replacing those marginal distributions by point masses, then separately
reversing site rate summaries on copies, left both entire 596-row CLI
results and four arrays of projected quantities identical. The joint
calculation recomputes posteriors. This check does not validate those
external marginal probability tables for other applications.
Omitting DDX39B gives −0.0019 [−0.0172, 0.0139] for the primary test.

[Per-gene estimates](genes.tsv) · [All contrasts](contrasts.tsv) ·
[Excluding DDX39B](sensitivity.tsv)
