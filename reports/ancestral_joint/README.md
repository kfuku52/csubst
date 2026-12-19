# The effects of sharing the ancestor and rate category

The same near/far ωC contrast can be made up of very different N and S
contrasts. In PGK the S trend in the separate-edge codon analysis largely
vanished when the common ancestor and rate were integrated once. The N
trend increased by a similar amount. In PEPC the absolute ωC contrast
increased. Neither protein showed better held-out count prediction from
adding a Cα term to whole-sequence divergence under joint observations
and joint predictions.

[Protocol and equations](PROTOCOL.md) · [Run on specified branches](../ancestral_coupling/USAGE.md)

## Development proteins

Each cell shows the signed difference in natural logs between the nearest
and farthest quartiles. The ωC column equals N minus S. The first two
rows per protein reuse the same expected counts. The last two use the
same observed counts. The analysis uses 7,605 PEPC and 1,452 PGK clade
holdouts, including 60 and 26 sister pairs respectively.

| Gene | Shared ancestor and category for | N | S | ωC |
| --- | --- | ---: | ---: | ---: |
| PEPC | Neither | +0.018 | +0.219 | −0.201 |
| PEPC | Observations | +0.080 | +0.337 | −0.257 |
| PEPC | Observations and expectations | +0.079 | +0.317 | −0.239 |
| PGK | Neither | +0.275 | −0.293 | +0.568 |
| PGK | Observations | +0.579 | +0.010 | +0.568 |
| PGK | Observations and expectations | +0.570 | −0.042 | +0.612 |

On non-sisters the corresponding ωC contrasts under full integration
were −0.241 and +0.621. The change from separate-edge estimates is
therefore present beyond sisters.

At fixed joint observations, [integrating predictions](development_expectation.tsv)
improved the unadjusted N count score by 0.00725 in PEPC and 0.01328 in
PGK per observed N match. S count scores improved by 0.01149 and 0.02827
per S match. The change in N/S odds score per N match was +0.00075 and
−0.00346. The whole alignment informs the fitted model and reconstruction.
Better prediction of these fitted counts cannot establish biological accuracy.

[Held-out comparisons](development.tsv) use background clades for the
additional calibration. With fully integrated predictions, the Cα decay
alone changed the log contrast from −0.239 to −0.296 in PEPC and from
+0.612 to +0.530 in PGK. Whole-sequence decay gave −0.465 and +0.401.
Adding contact decay to whole-sequence decay changed the count log
score by −0.00038 and −0.00050 per N match, and the allocation score
by −0.00048 and −0.00113. The bounded contact adjustment changed each
uncorrected contrast by less than 0.006. The additional agreement in
this model is nonnegative and can reach its lower boundary.

## Replication across 37 mammalian enzymes

[Gene scores](genes.tsv) · [Signed changes](trends.tsv) ·
[Contact comparisons](contrasts.tsv) · [Prediction changes by gene](expectation_genes.tsv) ·
[Mean prediction changes](expectation.tsv)

All three analyses used the same 144,039 clade pairs. Both unadjusted
expectations were positive throughout. Averages give each gene equal
weight. The table uses signed log near/far contrasts without the extra
structural calibration. Sharing the ancestor and category increased
both component contrasts, leaving their difference relatively stable.

| Pairs | Shared for | N | S | ωC |
| --- | --- | ---: | ---: | ---: |
| All | Neither | +0.4186 | +0.1140 | +0.3046 |
| All | Observations | +0.4876 | +0.2013 | +0.2863 |
| All | Both | +0.4867 | +0.1943 | +0.2924 |
| Terminal | Neither | +0.2638 | +0.1283 | +0.1355 |
| Terminal | Observations | +0.3320 | +0.2021 | +0.1299 |
| Terminal | Both | +0.3325 | +0.1979 | +0.1345 |

With joint observations fixed, integrating the expectations changed
the unadjusted count scores by +0.02688 [0.01739, 0.03510] per N
and +0.04298 [0.04038, 0.04564] per S. At the same time the odds and
allocation scores fell by 0.01374 [0.00792, 0.02093] and 0.01378
[0.01054, 0.01705] per N. Intervals here and below are percentile
intervals from 10,000 draws of complete genes.

Under full integration, adding contact decay to the global fit reduced
the absolute log near/far contrast by 0.00801 [−0.00084, 0.01661].
The count gain was +0.00055 [−0.00063, 0.00187], the odds gain
+0.00073 [−0.00087, 0.00246] and the allocation gain −0.00394
[−0.00654, −0.00158]. The bounded contact model gave a small reduction
over constant agreement (+0.00248) and little over global agreement
(+0.00001). On 46,414 terminal pairs the incremental decay term improved
the odds score (+0.00206 [0.00041, 0.00420]) while allocation got worse
(−0.00662) and the near/far reduction was +0.00025.

Removing sisters **only when scoring** left 142,440 pairs. With joint
observations and predictions the absolute log contrast changed from
0.36595 to 0.34755 with contacts alone, 0.28169 with whole-sequence
decay and 0.27389 with both. The last increment was +0.00780
[−0.00086, 0.01614]. Contact decay alone also had no clear advantage
over either linear or shuffled neighbors. These controls use the same
parental context as the separate analysis. Changing how ancestors
enter the counts did not isolate an additional structural benefit.

## Implementation checks

[messages.py](messages.py) traverses the tree once per block of sites,
keeping separate destination features for observations and predictions.
A message carries conditional probabilities at the upstream state for
all relevant descendant branches. At a split, integrating the product
over a single category and state gives both N and S counts. Two further
products with the opposite edge's N mass give the two integrated
destination marginals for the agreement bound.

* [Exhaustive tests](check_messages.py) enumerate 4,096 assignments
  per rate category on a small tree with ambiguity, missing data, a
  zero-length edge, a polytomy and three categories including a zero
  rate. Five matrices match the exact calculation. Branch order, label
  order and block size leave the results unchanged within numerical
  precision.
* All 9,057 held-out observed pair totals agreed with the joint CLI,
  with maximum absolute discrepancy below 5 × 10⁻¹⁴. The independent
  [shared prediction implementation](../omega_low_count_20261116/shared_expected.py)
  agreed to 1.6 × 10⁻¹⁴ or better on 12 pairs per protein selected by
  distance and branch type. The separate-edge fit recovered the prior
  decay and bounded predictions and allocation scores.
* [Perturbing the observed matches](check_fit.py) on every pair touching
  either scored fold left the fold's coefficients and predictions
  unchanged. This holds conditional on fixed projections and context.

## Reproduction

Run from the repository root using the [enzyme panel environment](../ancestral_enzymes/README.md).
The study used CSUBST 1.19.14 sources at b058daa, macOS arm64, Python
3.12.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and ETE 4.4.0.
The development fits were bundled ECMK07+F+R4 fits from IQ-TREE 2.3.6.
The other genes use IQ-TREE 3.1.4. Set `work` to a fresh study directory
containing the original `controls`, `fits`, `predictions`, `gene-controls`
and `coupled` results from the [clade runs](../ancestral_coupling/README.md).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
scripts=reports/ancestral_joint
python "$scripts/check_messages.py"
python "$scripts/check_fit.py"
for gene in PGK PEPC
do
  src="$work/controls/$gene"
  ref="$work/reference/$gene"
  mkdir -p "$ref"
  cp -R "$src/iqtree" "$ref/iqtree"
  cp "$src/tips.fa" "$src/tree.nwk" "$ref/"
  p="$ref/iqtree/reference"
  python -m csubst search --alignment_file "$ref/tips.fa" --rooted_tree_file "$ref/tree.nwk" \
    --expectation_method codon_model --drop_invariant_tip_sites no --output_stat any2spe \
    --exclude_sister_pair no --random_seed 892 --b no --threads 1 --blas_threads 1 --float_digit 17 \
    --iqtree_treefile "$p.treefile" --iqtree_state "$p.state" --iqtree_rate "$p.rate" \
    --iqtree_iqtree "$p.iqtree" --iqtree_log "$p.log" --pair_posterior joint --outdir "$ref/result"
done
python "$scripts/projection.py" "$work/controls" "$work/projected" --reference "$work/reference"
python "$scripts/fit.py" "$work/controls" "$work/controls" "$work/gene-controls" "$work/joint-controls" --cached-controls "$work/projected"
python "$scripts/evaluate_panel.py" "$work/joint-controls" "$work/joint-development" --controls
python "$scripts/fit.py" "$work/fits" "$work/predictions" "$work/coupled" "$work/joint-fits"
python "$scripts/evaluate_panel.py" "$work/joint-fits" "$work/joint-summary"
```

Use `--available` on the enzyme fitting command for completed genes only.
Repeat without it before scoring. Separate-edge results are checked against
the earlier holdouts for every gene. The CLI comparison is a research
option of [estimate.py](../ancestral_coupling/estimate.py). No CSUBST
package settings are changed.
