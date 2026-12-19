# Refitting the same proteins without mammalian tips

[Protocol](PROTOCOL.md) · [Decisions](manifest.tsv) · [Taxa passing each sequence filter](taxa.tsv)

The human-aligned coding positions and structures are shared with the
[37-enzyme study](../ancestral_enzymes/README.md). The fitted observations
and trees use disjoint tips. Seventeen genes retained 20–37 nonmammalian
sequences each (median 29), and the remaining 20 fell below the minimum
of 20 eligible sequences. This selects relatively conserved proteins.
The two panels also differ in taxonomic coverage, divergence, amount
of missing sequence and the likely fit of a human reference structure.
Any comparison is conditional on these 17 families.

## Preparation

Use the same reference data, CSUBST 1.19.14 code at b058daa and environment
as the [initial study](../ancestral_enzymes/README.md#reproduce-the-inputs)
on macOS arm64, with IQ-TREE 3.1.4, Python 3.12.15, Biopython 1.89,
ETE 4.4.0, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.2. Start in the
repository root. The input script checks the two UCSC digests, original
human protein matches, original mammalian alignments and coordinate hashes
before using nonmammalian sequences. It then verifies the taxon lists
and input file hashes. Two independent runs yielded byte-identical
directories, including all 17 pruned trees, coding alignments,
coordinates and contact maps. No new transcript or coordinate search
is performed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_taxa
python "$d/select_taxa.py" "$work/raw" "$work/panel" "$work/other-taxa"
python "$d/refit_taxa.py" "$work/other-taxa" "$work/other-fits"
```

Each new fit uses one thread. To continue completed genes with the same
environment, add `--resume`. Fit seeds use the original 48-candidate
list. The control with separate taxon groups uses a human-anchored genome
alignment, so a separate tree fit does not establish orthology.

## Results after removing all mammalian tips

[Per-gene values](genes.tsv) · [Paired comparisons](contrasts.tsv) ·
[Excluding FBP1](sensitivity.tsv) · [Fit checks](quality.tsv) ·
[Unrounded counts](diagnostics.tsv) · [Safe refit](safe.tsv)

**The prespecified increment over whole-sequence decay in the ordinary urn
was uncertain. The persistent local site predictor transferred.** These
results distinguish a near/far change from the ability to predict which
sites will have matching N changes. There is no observed biological truth
for ωC here.

The two samples contain 70,656 mammalian and 14,172 nonmammalian
sister-excluded pairs from the same 17 proteins. Each protein contributes
equally. Intervals use 10,000 paired resamples of genes. Near/far values
are mean absolute log ratios. The last column is the decrease when adding
contact decay to global decay. Distances are ranked within each protein
and panel. Larger absolute ratios on the new sample can reflect broader
divergence, taxonomic composition, missingness or the fitted models.

| Nonmammalian model | Original | Contact | Global | Both | Increment (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empirical_all | 1.29513 | 1.19793 | 1.01443 | 1.00238 | +0.01205 [−0.04226, 0.06557] |
| Codon | 1.48605 | 1.38414 | 1.21835 | 1.17906 | +0.03929 [0.00062, 0.07773] |

For the matched mammalian data these increments were +0.02219 and
+0.00248. The paired differences between panels were −0.01013
[−0.06366, 0.04423] and +0.03681 [−0.00614, 0.07765]. The effects
after requiring edge lengths of at least 1/L (12,657 nonmammalian
pairs) were +0.01520 and +0.03783, both with intervals spanning zero.
On the nonmammalian sample the joint decay fit worsened allocation
relative to global by 0.01417 in the ordinary urn and 0.01046 in codon.
The count changes were +0.00255 and −0.00221. With a common limit on
the total coefficient the near/far gains were −0.01488 and −0.00409.
Expanding the global limit alone yielded +0.06229 and +0.09378.
Contact decay alone showed no clear advantage over linear neighbors
and lost to the shuffled map in the ordinary urn.

### Frozen local site weights

The signed Gaussian contrast compares two residues at the same sequence
offset on opposite sides of the focal site. A negative coefficient puts
more expected N matches where the closer residue typically has greater
ancestral divergence. In the table, each model starts with global
decay and has the same total expected N as that fit. The primary gain
is change in allocation log score per observed N match on the new
sample. The last two rows transfer the site averages from the mammalian
tips directly. The coefficient is always −4, including for the swaps.

| Source of site mean | Model | Allocation vs global (95% interval) | vs swap | Count vs global | Near/far reduction vs global |
| --- | --- | ---: | ---: | ---: | ---: |
| Nonmammalian training folds | Urn | +0.03409 [0.02054, 0.04698] | +0.04331 | +0.00044 | +0.00670 |
| Nonmammalian training folds | Codon | +0.03824 [0.02381, 0.05211] | +0.04696 | +0.00008 | +0.00555 |
| Mammals | Urn | +0.01095 [0.00474, 0.01755] | +0.01237 | +0.00009 | +0.00225 |
| Mammals | Codon | +0.01204 [0.00568, 0.01858] | +0.01336 | +0.00005 | +0.00121 |

The first two rows improved allocation in 16/17 genes each. The
near/far reductions had intervals [0.00243, 0.01055] and [0.00321,
0.00797]. These are small relative to the residual contrast above one.
The fitted folds can differ in their contribution to each band. Test
folds for this comparison share a single normalizer within a protein.

Subtracting the site average and using coefficient +1 yielded smaller
allocation gains of +0.00238 [0.00094, 0.00377] and +0.00283 [0.00132,
0.00436]. This residual predictor increased the absolute near/far
contrast by 0.00252 and 0.00443. Persistent differences in location
and the much smaller changes between pairs can therefore have different
uses. The results support transfer of site information across these
taxa, with a limited effect on branch-pair ωC.

## Quality and reproduction

All 17 searches were verified. The full tables had 20,516 pairs,
including 911 with missing expectations on edges adjacent to the root.
These edges are excluded from clade tests. There were 14,444 eligible
clade pairs before removing 272 sisters. For GAPDH position 2 and PKM
position 126, every nonmammalian sequence was missing. Both columns
had zero observed and expected N mass, zero branch N mass and no
parental comparisons. The FBP1 state table had nonfinite values
after likelihood optimization. The safe refit gave the same likelihood,
distances and counts for all 1,487 pairs, with the same state-table
warnings. CSUBST recomputed the internal posteriors for the analyzed
counts. See [quality checks](../ancestral_enzymes/QUALITY.md).

Excluding FBP1 reduced the codon incremental decay effect to +0.03576
[−0.00462, 0.07656]. For the local background predictor the urn and
codon allocation gains were still +0.03295 and +0.03782, with near/far
reductions of +0.00624 and +0.00508. These sensitivity results were
computed after the warnings were identified.

After the steps above, use the original [clade predictions](../ancestral_enzymes/README.md),
[unrounded results](../ancestral_enzymes/QUALITY.md) and
[signed curves](../ancestral_sidechain/SIGNED.md). Each new comparison
first checks the corresponding mammalian counts and fixed coefficients.

```sh
d=reports/ancestral_taxa
python reports/ancestral_enzymes/fit_quality.py "$work/other-fits" "$work/other-safe" \
  --panel taxa --safe-refit "$work/other-taxa"
python "$d/check_taxa.py" --fits "$work/other-fits"
python "$d/predict.py" "$work/fits" "$work/predictions" "$work/precision" "$work/signed-curves" \
  "$work/other-fits" "$work/taxa-predictions"
python "$d/evaluate_taxa.py" "$work/taxa-predictions" "$work/taxa-summary" --quality "$work/other-fits/quality.tsv"
```
