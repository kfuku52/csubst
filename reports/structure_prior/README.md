# Can protein packing improve pairwise ωC?

**Keep structure weighting experimental.** Local packing helped predict the
positions of nonsynonymous changes in both example proteins. Much of the
improvement in pooled ωC on synthetic data came from modeling N separately
and allowing for uncertainty shared by two branches. With that control,
adding contact counts made the held-out prediction of matching changes
slightly worse in both proteins. This experiment leaves CSUBST defaults,
the CLI, and the [existing exploratory method](../../docs/STRUCTURE_WEIGHTING.md)
unchanged.

## What changed in the prototype

The [previous test](../scientific_review_20260910/RESOLUTION_EPISTASIS.md)
used a site feature multiplied by an independent branch context. Here the
structural information describes **which sites can tolerate N changes**.
The prototype needs no external branch score. It tests a static prior on
site rates, with no inference of interactions between residues.

* In [prior.py](prior.py), compute the number of other Cα atoms within 8 Å
  (degree), or sum inverse squared Cα distances to the rest of the chain
  (weighted contact number, WCN). Reverse and standardize each feature
  across mapped sites, clip to ±3 and use zero for missing sites. Lower
  packing gives larger values of x. For background on packing and rate
  variation see [Shahmoradi and Wilke](https://pmc.ncbi.nlm.nih.gov/articles/PMC5292938/)
  and [Marcos and Echave](https://doi.org/10.7717/peerj.911). The latter
  also considers side-chain geometry.
* Estimate a distribution over sites from empirical N counts per eligible
  branch. Mix it with a prior proportional to exp(βx) using a prior weight
  w. Choose w in [0,1] and β in [0,2] by leave-one-branch-out predictive
  log score within the training set. Allow the uniform target (β = 0) to
  win. Sites with zero training support use the prior. The structural
  weight is learned per training set. Its relative effect is greatest at
  sites with few events.
* Refit destination rates with the new parental exposures. Keep observed
  N totals per branch and reuse the CSUBST Wallenius inclusion solver.
  The diagnostic uses pairwise any2spe. The pooled synonymous expectation
  from the CLI is fixed for all contrasts.
* A separate variant accounts for uncertainty shared by two draws. For
  site probabilities p and training event mass M, interpret M/(1−w) as
  the effective Dirichlet posterior concentration T. Replace the squared
  mean p² by the second moment p² + p(1−p)/(T+1). This multiplies each
  matching site's contribution by 1 + (1−p)/(p(T+1)). Use unity for zero
  mass, zero probability or w = 1. This identity is exact for two
  categorical draws from the same Dirichlet-distributed profile. Applying
  the multiplier after nonlinear urn inclusion is a low-inclusion
  approximation. Fractional endpoint counts, gaps and fitted shrinkage
  also make T approximate. No branch-pair P values are inferred.

The matched control N uses the same N-only estimator with a uniform prior.
NS uses the original N+S site rates fitted on the same training IDs.
Shuffle permutes WCN among mapped residues with seed 2911. A suffix
`_moment` adds the second-moment adjustment. CLI denotes the ordinary
all-branch empirical_all result, which uses more data than the held-out
methods. Improvements over CLI alone cannot identify a structural effect.

## Results

### Real clade holdouts

Losses below are in natural log units per observed event. Lower is better.
Site loss scores the distribution of N over eligible sites. Pair loss sums
E − O log E over all branch pairs, including zeros, then divides by total
observed N matches. It evaluates a predictive mean with fractional
observations. Empirical ωC has no known target here.

| Protein | Pairs | N site loss | WCN site loss | N pair loss | Degree pair loss | N + moment pair loss | Degree + moment pair loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | 7,605 | 6.2283 | 6.2213 | 1.1640 | 1.1658 | 1.0943 | 1.0963 |
| PGK | 1,452 | 5.6074 | 5.5827 | 2.3423 | 2.3458 | 2.2129 | 2.2181 |

WCN with the moment adjustment also raised pair loss to 1.0979 and 2.2240.
Using only 12 training branches increased the site prediction benefit.
Degree and WCN both raised pair loss against N with the moment adjustment
in all eight subsamples of each protein. These repeats share observations.

An initial five-clade split left only two training branches for one PEPC
comparison and gave an apparent WCN improvement. We replaced it with a
topology-only balancing rule. Split the largest subtrees until no block
exceeds one fifth of all training branches. Greedily allocate whole
subtrees to the least populated of five folds. PEPC had 14 subtrees and
PGK had nine. Exclude ancestral connectors. Withhold both relevant folds
for each pair, including within-fold pairs. This left 73–103 and 32–46
training branches respectively. Site contributions recur across fold
combinations. For the sparse check, restrict each training set using
eight random branch orders (seeds 3000–3007). All holdouts concern the
N estimator. IQ-TREE fitting, joint endpoint inference and the common S
estimate use the full alignment. Branch pairs are dependent.

### Simulated recovery

Each cell is the mean absolute error of pooled ωC over 24 replicates.
The first panel used 96 alignments. The short-background replication
used another 120 with distinct seeds. The original sparse test reuses
the same alignments as the full training test.

| Training and scenario | True ωC | CLI | N | Degree | N + moment | Degree + moment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 114 branches, exposed sites faster | 1 | 0.519 | 0.183 | 0.172 | 0.120 | 0.120 |
| 12 branches, exposed sites faster | 1 | 0.519 | 0.606 | 0.323 | 0.218 | 0.205 |
| 12 branches, added convergence | 1.940 | 0.892 | 1.070 | 0.567 | 0.395 | 0.373 |
| Short background, exposed sites faster | 1 | 1.084 | 1.054 | 0.656 | 0.313 | 0.290 |
| Short background, added convergence | 2.105 | 2.114 | 2.117 | 1.297 | 0.623 | 0.565 |
| Short background, shared N and S rates | 1 | 0.173 | 0.668 | 0.354 | 0.220 | 0.194 |
| Short background, shuffled rates | 1 | 1.055 | 0.974 | 0.968 | 0.250 | 0.248 |
| Short background, constant rates | 1 | 0.299 | 0.378 | 0.377 | 0.308 | 0.306 |

![Paired gain in the short-background simulation](contacts.png)

The panels have different horizontal scales. In the short-background test,
degree reduced error by 0.397 [0.333, 0.463] when only N varied with
exposure. After the moment adjustment the gain was 0.023 [−0.014, 0.075].
The corresponding gain with added convergence was 0.059 [−0.011, 0.152].
All five intervals with the moment adjustment included zero. Even the
combined method overestimated the short-background null in the exposure
condition (mean ωC 1.265). When N and S varied together, the existing CLI
outperformed the combined method. There is no general correction here.

[sim.tsv](sim.tsv) contains all contrasts, including WCN and both shuffled
controls, mean ωC, absolute error and relative absolute ECN error.
Positive gain means reduced error relative to the named comparator.
Intervals are descriptive percentile intervals from 10,000 paired
bootstrap samples of seeds within a scenario. They do not adjust for
exploring multiple methods. [omega_by_seed.tsv](omega_by_seed.tsv) and
[real.tsv](real.tsv) give the underlying estimates and real-data repeats.

## Simulation design and inputs

The scaffold and stationary ECMK07 generator come from the
[PEPC simulator](../omega_low_count_20261116/epistasis_distance.py).
There are 971 sites and 24 focal terminal branches of length 0.08, giving
276 pairs per alignment. The replication multiplies all other branch lengths
by 0.1. Training uses the other 114 eligible branches or a random subset of
12. Seeds 81101–81124 and 92101–92124 are paired within panels.

For surface-dependent variation, quartiles of chain-A solvent-accessible
area assign multipliers 0.10, 0.40, 1.00 and 2.50 to the nonsynonymous
off-diagonal entries of Q. Unmapped sites use 1. The diagonal restores
zero row sums. This preserves detailed balance. Common scales all of Q.
Permuted shuffles the site assignments, and flat uses the original Q.
Area uses heavy atoms and the Shrake–Rupley algorithm with 200 points per
atom. Neither fitted predictor receives the areas or the rate classes.

For excess convergence, at a random 20% of sites the focal branches
share a uniform quantile when drawing the destination conditional on
an N event. Grouping codons by amino acid before this draw preserves the
single-branch transition probabilities. This is a statistical positive
control. For each pair, integrate over the parental joint distribution
diag(π) exp(Qd), where d is the parent-to-parent distance. The independent
endpoint kernels give the null counts. For shared draws the intersection
lengths of the two conditional quantile intervals give the probability
of matching a given destination. The expected S count is unchanged.

The target is total generating N matches divided by total null N matches.
The estimate is (ΣOCN / ΣECN) / (ΣOCS / ΣECS) within a replicate. This
assesses a pooled estimand only. It cannot establish performance on
individual sparse pairs, higher arities, other protein families, or the
substitution-model estimator. Each simulated alignment was independently
refitted with IQ-TREE ECMK07+F. CSUBST logged its empirical codon frequency
fallback for all 216 IQ-TREE 3 reports. The fit omits the simulated
site classes. Real inputs use the bundled ECMK07+F+R4 IQ-TREE 2.3.6 fits.

The two feature tables use Cα coordinates from chain A. The highest-scoring
global alignment among Flaveria tips mapped 916 of 971 PEPC columns to
[RCSB 3ZGE](https://www.rcsb.org/structure/3ZGE) via
Flaveria_australasica_Z25853, with 915 identical residues. For PGK, the
[normalized 2X15 chain](../3di_pilot_20260910/references/PGK_2X15_A/reference.pdb)
mapped 408 of 417 columns via Homo_sapiens_ENSG00000102144 with all 408
identical. The mapping uses sequence similarity only.

## Reproduction

Run from the repository root in an editable development environment with
IQ-TREE on PATH. The run used CSUBST 1.19.14 based on ec691d4, macOS 27.0.1
arm64, Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2,
ETE 4.4.0 and IQ-TREE 3.1.4. The experimental interbranch calibration
was disabled. Allow about 8 GiB for the temporary files. Use a fresh
directory for each panel. All CLI fits use one thread per job.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
work=$(mktemp -d)
report=reports/structure_prior
for ds in PEPC PGK
do
    mkdir "$work/$ds"
    cp csubst/dataset/"$ds".alignment.fa* csubst/dataset/"$ds".tree.nwk "$work/$ds/"
done
python "$report/check.py"
python "$report/evaluate.py" "$work" "$work/moment.tsv"
python "$report/evaluate.py" "$work" "$work/thin.tsv" --thin
python "$report/panel.py" "$work/main" --jobs 6
python "$report/evaluate.py" "$work/main" "$work/sim_moment.tsv" --simulated --jobs 6
python "$report/panel.py" "$work/replication" --jobs 6 --short
python "$report/evaluate.py" "$work/replication" "$work/short.tsv" --simulated --jobs 6
python "$report/summarize.py" "$work"
```

The evaluation checks a reconstruction of the ordinary all-branch N
expectation against each CLI output before comparing alternatives. The
small checks cover structural shrinkage, a Beta second moment and direct
enumeration of matching endpoints. The two feature tables are included.
To regenerate them optionally, use Biopython 1.89 in the same environment.
The script verifies the PDB file digest before mapping.

```bash
curl --fail --show-error --silent --location 'https://files.rcsb.org/download/3ZGE.pdb' -o "$work/3ZGE.pdb"
python "$report/features.py" "$work"
cmp "$work/PEPC.tsv" "$report/PEPC.tsv"
cmp "$work/PGK.tsv" "$report/PGK.tsv"
```

## Verification on the source checkout

* `python -m pytest -q tests/unit/test_empirical_urn.py tests/unit/test_omega_epistasis.py tests/integration/test_epistasis_validation.py tests/parity` passed all 82 tests.
* `make test-fast lint typecheck` passed with 1,984 tests passing and six
  optional tests skipped (four require torch, two require gemmi).
  `make docs-check WIKI_DIR=../csubst.wiki`, `git diff --check` and
  `python -m ruff check reports/structure_prior` passed.
* One sparse PGK optimization exhausted the initial line search. Increasing
  the line-search budget to 80 allowed all fits to complete with the
  original tolerances. The full real-data holdout replay from fresh input
  copies matched byte for byte. All 143 reported MAEs were cross-checked
  against the exported per-seed ratios.
* This is a report-only change. The full integration and process suites,
  separate native and fallback lanes, and installed-wheel checks were
  outside the scope of this experiment.
