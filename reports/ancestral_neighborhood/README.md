# Do differences between ancestral neighborhoods explain the ωC distance trend?

**The new adjustment flattened both urn profiles. Its predictive value depended
on the protein.** Contact weighting improved held-out N match counts in PEPC
and slightly worsened them in PGK. Whole-sequence divergence alone predicted
counts better than contact weighting in both. A control with a genuine
distance gradient showed that part of such a signal can disappear even
when no local interaction exists. Keep the adjustment experimental.

![Distance profiles and held-out count score changes](results.png)

## Real-data results

The main comparison uses the N-only urn with held-out clades from the
[previous study](../structure_prior/DISTANCE.md). Each row shows the ratio R
of pooled any2spe ωC in the nearest and farthest parent-distance quartiles.
The score columns show the improvement in predicting the number of N matches,
in natural log units per observed match, multiplied by 1,000. Positive scores
favor the adjustment. Each protein has one set of observed counts across methods.

| Adjustment | PEPC R | PGK R | PEPC score | PGK score |
| --- | ---: | ---: | ---: | ---: |
| None | 1.644 | 1.464 | 0 | 0 |
| 3D neighbors | 1.433 | 1.351 | +12.18 | −0.91 |
| 3D neighbors, pair totals fixed in fit | 1.548 | 1.310 | +5.61 | −5.63 |
| Linear neighbors | 1.464 | 1.318 | +11.25 | −1.97 |
| Random neighbors | 1.571 | 1.441 | +3.19 | +1.12 |
| Whole sequence | 1.076 | 1.379 | +19.42 | +4.80 |
| Whole sequence and 3D neighbors | 1.070 | 1.315 | +19.93 | +1.35 |
| Parent distance | 1.069 | 1.299 | +10.90 | +8.13 |
| Parent distance and 3D neighbors | 1.064 | 1.277 | +13.33 | +5.89 |

* With 7,605 PEPC pairs and 1,452 PGK pairs, contact weighting reduced
  |log R| by 27.6% and 21.2%. The previous static WCN prior gave −0.18%
  and +3.04% on the same baseline. The continuous slopes moved from
  −0.480 to −0.369 and from −0.464 to −0.357. Excluding distance zero
  or using only terminal pairs retained both directions of change.
* In [subtree deletions](deletions.tsv), contact weighting reduced |log R|
  in 13/13 PEPC and 9/9 PGK checks. Count prediction improved in 13/13
  and 3/9. We removed evaluation pairs touching one subtree while keeping
  the predictions and original distance boundaries fixed. The checks
  overlap and do not give independent sampling intervals.
* For N versus S odds the respective gains were +0.01312 and +0.00069
  per N match. Predicting the distribution of matches among sites within
  a pair gave −0.00689 and +0.00040. The gains for total counts do not
  establish a site-specific mechanism. Allowing contacts in addition to
  whole-sequence divergence changed count scores by +0.00051 and −0.00345.
* The N+S urn with held-out clades gave R of 1.802 → 1.635 for PEPC and
  1.671 → 1.590 for PGK. The unmodified codon model starts on the other
  side of one for PEPC. Contact weighting moved R from 0.818 to 0.785,
  increasing the absolute log contrast. In PGK it moved 1.765 to 1.670.
  The conclusions depend on the starting expectation.

## Estimator

[calibration.py](calibration.py) uses amino-acid marginal posterior vectors
at the two parent nodes. At each supported site j compute their total
variation distance, half the L1 difference. Identical distributions and
sisters have distance zero. This measures a difference in distributions.
It does not give the joint posterior probability of unequal amino acids.

For each focal site i average those distances over available Cα neighbors
within 8 Å with alignment index separation greater than two. The excluded
positions include the focal site. [PEPC](PEPC.contacts.tsv) and
[PGK](PGK.contacts.tsv) use the [earlier structure maps](../structure_prior/README.md)
and have 2,688 and 1,339 qualifying undirected edges. The linear control
selects the same number of mapped residues nearest in the alignment.
Random controls sample that many mapped residues outside ±2 independently
for each site with seed 44117. The global predictor averages all supported
positions except the focal site. The tree control uses the parent path length.
Use the intersection of supported pair-sites across predictors, 75.23%
of PEPC and 96.88% of PGK. Unavailable cells retain their original
expectations. The random map is a single control.

Let E and Y be the baseline expected and observed N matches at a pair p and
site i. They sum products of the two branches' destination-specific profiles.
The latter use joint endpoints on each edge. With divergence vector D, use

    F[p,i] = exp(−β · D[p,i]) / Z[i]
    Z[i]   = Σ_train E[p,i] exp(−β · D[p,i]) / Σ_train E[p,i]
    ECN'[p] = Σ_i E[p,i] F[p,i]

Z uses supported training cells at each site. Use factor one with no
supported training mass. Each coefficient is constrained to [0, log(100)].
Estimate β by maximizing the training log score of the allocation of Y
across pairs conditional on each site's total. The objective is proportional
to Σ Y log F. This holds each site's total fitted training expectation
fixed. The optional second-moment multiplier depends on the site alone,
so it cancels from the fitted conditional allocation. The S channel is
unchanged. No coefficient is chosen by minimizing the distance trend.

The follow-up variant `within_contact` profiles out both pair and site
intercepts in training. Iterative proportional fitting matches both
observed margins at each trial coefficient. Only the estimated divergence
coefficient and site normalization above are used on held-out pairs.
This tests whether local divergence helps after removing the information
in the training pair totals. The variant was added after evaluating the
first adjustment and is exploratory.

## What the validation covers

Each of the 15 combinations of five clade folds uses training pairs from
outside both scored folds, excluding ancestral connectors. The two urn
site-rate profiles N and NS and their route rates use only training branches.
The N-only baseline is a research estimator. The joint ancestral
reconstruction, tree, codon model, and pooled S expectation use all tips.
Branch totals are conditioned upon. This is a conditional prediction
exercise on two proteins. It establishes neither independence from ASR
nor false-positive control, and no biological truth is assigned to R = 1.

[Summary](summary.tsv) covers N, NS, the N second-moment variant and the
codon model. Each quartile sums the four counts before computing
(OCN/ECN)/(OCS/ECS). Ties stay together. The continuous slope uses the
log ECN/ECS offset from the previous study. Score changes relative to the
same baseline are divided by the total observed N matches. With Y and E
now summed over sites per pair, S observed and expected counts U and V,
and G = log(E'/E), the contributions are

* `count_gain` uses Y G − (E' − E).
* `odds_gain` uses Y G − (Y + U) log((E' + V)/(E + V)).
* `allocation_gain` uses Σ_i Y[p,i] log F[p,i] − Y G.

[Coefficients](coefficients.tsv) follow the component order in each model
name. `beta_second` is zero for single predictors. Training and test sizes
are numbers of pairs.

[Stress test](stress.tsv) keeps the real divergence features and N
expectations but sets the generating mean to E exp(−0.5 dist_bl), with
S at its expected value. This deterministic check contains a genuine
distance gradient and no local effect. The first method removed some
of that gradient (PEPC 1.908 → 1.716, PGK 1.463 → 1.376). Conditioning
on pair totals preserved both ratios. This is an expected-count check,
with no sequence simulation or assessment of finite-sample power.

## Reproduction and checks

Run from the repository root with the editable development environment.
This experiment used CSUBST 1.19.14 based on ec691d4, macOS 27.0.1 arm64,
Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and the bundled
PEPC and PGK IQ-TREE 2.3.6 ECMK07+F+R4 fits. Allow about 2 GiB of free
disk space. The included contact tables suffice for the main run.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
work=$(mktemp -d)
report=reports/ancestral_neighborhood
python "$report/prepare.py" "$work"
python "$report/run.py" "$work" --jobs 4
python "$report/summarize.py" "$work"
python "$report/check.py" "$work"
python "$report/plot.py" "$work"
```

The first step makes fresh input copies and runs both real search modes.
It requests site projections in a separate pass, reconstructs the pair
sums, and checks agreement with both CLI outputs and the previous
held-out baselines. Only K = 2 is evaluated. The second step writes
`PEPC.pairs.tsv` and `PGK.pairs.tsv` in the working directory. These
contain the four-count inputs and raw pair scores for the N baseline and
selected adjustments. The suffixes identify the predictor. Individual
ratios use the CSUBST raw rate and omega conventions with tolerance 1e−9.
The per-family `adjusted.tsv` files retain all ECN variants for scoring.
The experiment does not change CLI behavior, cutoffs or significance tests.

The optional contact-table rebuild requires Biopython 1.89 and the same
3ZGE PDB file as the prior study. It checks the file digest and agreement
with both earlier degree and weighted contact number tables.

```bash
curl --fail --show-error --silent --location 'https://files.rcsb.org/download/3ZGE.pdb' -o "$work/3ZGE.pdb"
python "$report/contacts.py" "$work"
cmp "$work/PEPC.contacts.tsv" "$report/PEPC.contacts.tsv"
cmp "$work/PGK.contacts.tsv" "$report/PGK.contacts.tsv"
```

The numerical checks cover symmetry, identical parents, gaps, graph
degrees, fallback factors, conservation of training mass, slope recovery
with pair and site effects, a zero-effect control and the stress test.
A fresh run reproduced the original models' predictions exactly. Separate
pandas quartile aggregation reproduced all 264 profiles and direct ratios
reproduced the exported per-pair scores.

`python -m pytest -q tests/unit/test_empirical_urn.py tests/unit/test_tree_core.py tests/unit/test_omega_epistasis.py tests/parity`
passed all 119 tests. `make test-fast lint typecheck` passed with 1,984
tests passing and six optional tests skipped (four require torch and two
require gemmi). The full integration and process suites, separate native
and fallback lanes, and installed-wheel checks were outside this report-only
change.
