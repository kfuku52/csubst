# Can a comparison based on sequence alone work without a structure?

The [primary comparisons](PROTOCOL.md) give all predictors the same
usable positions. Two masks depend on the structure, even for VA.
Global decay uses the shared contact, linear and shuffled coverage, and
the adjustment of site ranks requires an observed symmetric offset.
These restrictions help isolate the effect of the predictors on matched
cells. They leave open how much structure adds in a practical analysis
that can use every observed position. Specify this follow-up before
computing it or examining results on the 30 additional genes.

## Controls without any structural information

* Keep the original unrounded codon and empirical_all counts on the
  same sister-excluded branch pairs and clade splits. At a focal site
  compute the mean parental amino-acid total variation over **all other
  valid sites** in that pair. Require both focal parents and at least
  one valid other site. Otherwise leave that cell at its original
  expectation. Refit global decay on the background pairs with the
  original site-conditional criterion and the same bound.
* Use V and A as before on every site with training support. For a
  focal cell require only two observed parents and training support at
  the position. Sequence predictors have no dependence on coordinates,
  contact edges or the existence of a valid mirrored offset. Normalize
  ranks on all eligible sites. When adding P or its permutation S,
  keep V and A exactly the same. Rank P and S separately within the
  mapped, training-supported positions and set them to zero elsewhere.
  Use the original 5083 permutation over mapped residues. Do not
  discard observed cells when no mapping is available.
* Refit VA, VAP and VAS with the same [joint site and count
  likelihood](PROTOCOL.md) and [direct pair likelihood](../ancestral_pair_traits/PROTOCOL.md)
  on the 37-gene training panel. Use the [wider V control](RELAXED.md)
  with A, P and S limited to ±log(4) for the site models, and ±log(100)
  for all coefficients of the direct models. Retain the same penalty,
  equal gene weights, gene exclusions for both taxon panels and
  independent fixed coefficients for the 30 additional genes. Both
  models preserve total N expectations over the chosen group of pairs.
* Verify exactly invariant sequence predictions when coordinates are
  absent or scrambled. Check the previous counts, clade assignments
  and site-conditioned reference against the existing studies. Compare
  whole-sequence decay with the matched-coverage reference. Evaluate
  matching count and allocation log scores, conditional N/S score,
  absolute log near/far contrast and four-band dispersion. Compare VAP
  to VA, VAS and the unrestricted global reference for both estimators.
  Include the change in adding P relative to the matched-support
  version as a sensitivity check. Bootstrap paired genes as before
  (10,000 draws with seed 91183), retaining undefined estimates.
* The primary question is whether adding P reduces the absolute log
  near/far contrast versus VA for the empirical_all urn in additional
  genes. The direct model targets totals. The site model checks how
  gains are distributed between sites and branch pairs. Consider codon
  in parallel. The development and taxon results are exploratory.
  These contrasts measure prediction and stability, not the true ωC
  on any individual branch pair.

## Implementation

[all_sites.py](all_sites.py) computes the leave-one-position-out
sequence average without reading coordinates. For all sites with
background parent support, [the same rank transform](compose.py)
is used for V and A. Only the P and S columns change when supplying a
structure. The [two objectives](fit_all_sites.py) use sufficient
statistics pooled by site or by pair with zero-mass padding. In both
cases the score conditions on the fold's observed N total. The
[predictions](predict_all_sites.py) are evaluated against the same
unrounded counts, including the earlier matched-coverage global fit
as a numerical check. For this study `none` means the ordinary count
reference, `matched` the earlier global fit and `global` the new
all-position global fit.

[Independent checks](check_all_sites.py) recompute every masked
leave-one-position-out average by explicit indexing. Removing coordinates
and permuting them must leave the VA predictions identical. Perturbing
focal differences must leave the background ranks identical. The test
recovers the penalized likelihood of 24 fits directly from the
uncompressed predictions. A pilot on ACAA2, ACAT1 and ALDOA verified
48 parameter vectors and 18 predictions for ALDOA, including agreement
with the standard and matched-coverage counts and scores.

## Held-out performance

The primary comparison did not establish an additional reduction in
the ωC trend from packing. Mean absolute log near/far contrast changed
as follows for the 30 additional proteins. All entries are paired.
The first three columns of estimates require only sequence and tree
inputs. Intervals are 95% paired gene bootstrap intervals.

| Baseline | Raw | Global | Direct VA | Direct VAP | Reduction due to P | Improvements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Urn | 0.56127 | 0.44262 | 0.40895 | 0.40625 | 0.00271 [−0.00699, 0.01267] | 15/30 |
| Codon | 0.59765 | 0.44440 | 0.42448 | 0.42410 | 0.00038 [−0.00536, 0.00577] | 15/30 |

The first step improved the contrast in 25 genes for either baseline.
Adding direct VA to that reference reduced it by 0.03367
[0.00768, 0.05853] under the urn and 0.01993 [0.00300, 0.03582]
under codon. The respective N count score gains were 0.00458
[0.00221, 0.00713] and 0.00165 [−0.00056, 0.00365] per observed N.
Adding P to direct VA gave 0.00043 [−0.00060, 0.00159] and 0.00045
[−0.00017, 0.00114] for this score. The reductions in four-band RMS
were 0.00068 [−0.00249, 0.00391] and 0.00094 [−0.00045, 0.00227].
Reductions in the near/far contrast relative to the permuted VAS
were 0.00203 [−0.00814, 0.01226] and 0.00044 [−0.00514, 0.00567].
Such descriptive stability can coexist with attenuation of a real
signal or bias in the overall level.

The table compares the gain from P for two distinct objectives.
The site column measures changes in conditional log score for the
position of a match. The pair column measures changes in distance
stability with the predictor trained on totals. The estimates are
on different scales.

| Panel | Baseline | Site allocation | Pair near/far reduction |
| --- | --- | ---: | ---: |
| 37 mammalian enzymes | Urn | 0.00794 [−0.00088, 0.01621] | 0.00447 [−0.00685, 0.01498] |
| 37 mammalian enzymes | Codon | 0.01035 [−0.00017, 0.02110] | 0.00163 [−0.00395, 0.00735] |
| 17 nonmammalian enzymes | Urn | 0.00828 [0.00072, 0.01601] | 0.00738 [−0.00811, 0.02297] |
| 17 nonmammalian enzymes | Codon | 0.02121 [0.01067, 0.03176] | 0.00780 [−0.00137, 0.01647] |
| 30 additional proteins | Urn | 0.01738 [0.00526, 0.03010] | 0.00271 [−0.00699, 0.01267] |
| 30 additional proteins | Codon | 0.01957 [0.00475, 0.03608] | 0.00038 [−0.00536, 0.00577] |

Site allocation improved in 19 and 16 of the 30 new proteins.
The mean gains over the VAS site model were 0.01816 and 0.02128.
The incremental gains over VA fell by 0.01338 [0.00688, 0.02094] and
0.01064 [0.00305, 0.01933] when changing from the matched wider
control to all positions. Excluding DDX39B produced allocation gains
of 0.01751 and 0.01970 and distance reductions for the direct model
of 0.00285 and 0.00040.

The [456 fitted vectors](all_weights.tsv) have a maximum projected
gradient residual below 4.58 × 10⁻⁹. In the fits using all 37 genes
the site V coefficient reached the log(100) bound under both VA and
VAP. With VAP, coefficients on P were 0.5390 and 0.6048 under the
site objective and 2.7220 and 2.4726 under the pair objective. The
direct VA fits also reached the bound on V. Allocation gains could
reflect incomplete modeling of site rates.

See [1,512 gene estimates](all_genes.tsv), [360 contrasts](all_contrasts.tsv),
[72 differences between eligibility rules](all_interactions.tsv) and
[sensitivity to fit flags](all_sensitivity.tsv). The [separate sample
of eight proteins in nonmammals](../ancestral_replication/nonmammals/README.md)
is reported alongside the [attenuation experiment](SHRINKAGE.md).
[Repeated controls](PLACEMENT.md) examine the importance of assigning
P to the correct residue. For practical comparisons see [FOCAL.md](FOCAL.md).

## Reproduction

Use the [same reference fits and software](README.md#reproduction) and
[common set of profiles](../ancestral_structure/overview.py). The
following commands assume that the combined `profiles.tsv` has already
been generated. The predictive check on the independent proteins
uses the coefficients fitted on all 37 enzymes.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_all_sites.py"
python "$d/all_sites.py" "$work/fits" "$work/all-train"
python "$d/fit_all_sites.py" "$work/all-train" "$work/all-weights.tsv"
for panel in enzymes taxa replication
do
  case "$panel" in
    enzymes) root="$work/fits" ;;
    taxa) root="$work/other-fits" ;;
    replication) root="$work/replica-fits" ;;
  esac
  python "$d/predict_all_sites.py" "$panel" "$root" "$d/all_weights.tsv" "$work/all-$panel"
done
python "$d/evaluate_all_sites.py" "$work" "$d/all_weights.tsv" \
  reports/ancestral_structure/profiles.tsv "$work/all-summary"
```

The [evaluation](evaluate_all_sites.py) checks alignment of the raw
and matched-coverage comparisons and uses the same paired draws
of genes for VAP versus VA and their difference across coverage rules.
The latter combines both changes in eligibility and refitting.
