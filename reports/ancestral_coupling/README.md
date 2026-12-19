# A shared destination component for ωC

[The estimator](coupling.py) increases the expected number of coincident
N changes only up to the maximum agreement between two conditional destination
distributions. Its weight is fitted from background pairs. The amount added
at a site depends on whether the ancestral residues around that site have
similar amino-acid distributions. See [the protocol](PROTOCOL.md) for the
equation, assumptions, paired controls and planned comparisons.

[Run a comparison on a focal set](USAGE.md) with a coding alignment,
a rooted tree and either coordinates or a contact table. The research
command returns paired estimates under the codon model, empirical_all
urn and N second-moment baseline. The adjustment is experimental.

## When the true ancestral states are known

The [positive control](oracle.py) predicts expected counts conditional on
known parental codons under the actual rate classes. It integrates over
terminal outcomes, including the selection of a spatial driver. Each of
64 independent seeds per protein gives a different set of ancestral states.
Both the outcomes and the training counts use conditional expectations.
This deliberately removes noise in the number of observed matches, rate
estimation and reconstruction. The full-information reference uses the exact
[shared-quantile law](../ancestral_transfer/PROTOCOL.md), which can differ
from the maximum-agreement component.

With a spatial effect the contact model reduced the absolute error of the
near/far log contrast from 0.174 to 0.089 in PEPC and 0.101 to 0.047 in PGK.
The global model gave 0.105 and 0.064. With a **random** driver, the contact
model also reduced this error, from 0.163 to 0.076 and 0.085 to 0.030.
A reduction in that error alone does not identify the causal neighborhood.

The table compares contact to global agreement. Entries are gains in natural
log score per expected background match, multiplied by 1,000, with 95%
percentile intervals from 5,000 paired draws of whole ancestral realizations.
The allocation score conditions on each pair's total. Its sign separated
the two driver laws in this controlled experiment.

| Protein | Driver | Pair count | Allocation among sites |
| --- | --- | ---: | ---: |
| PEPC | 3D | +0.258 [0.236, 0.281] | +7.29 [7.11, 7.47] |
| PEPC | Random | +0.190 [0.173, 0.207] | −8.51 [−8.73, −8.28] |
| PGK | 3D | +0.214 [0.192, 0.237] | +4.64 [4.37, 4.92] |
| PGK | Random | +0.096 [0.085, 0.107] | −5.21 [−5.55, −4.89] |

[Full means](oracle.tsv) include a pure drift effect, a focal excess and the
unchanged background. [Paired differences](oracle_deltas.tsv) use candidate
minus control for scores and errors, so a negative error change is favorable.
The oracle uses **true background** means for the predictive scores and
the generating means with any focal excess for the reported ωC estimates.
The ceiling was reached by the generating background in every seed, as
checked by [compare_oracle.py](compare_oracle.py).

## Reproduce the checks

Use the [simulation environment](../ancestral_transfer/README.md) from the
repository root. This study used CSUBST sources at b058daa, macOS arm64,
Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and ETE 4.4.0.
The one- and two-worker runs reproduced every per-seed result identically.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
python reports/ancestral_coupling/check.py
python reports/ancestral_coupling/oracle.py "$work/known" --jobs 2
python reports/ancestral_coupling/compare_oracle.py "$work/known"
```

## Development genes after reconstruction

The contact fit improved prediction of N match counts relative to constant
or global agreement in both genes. In PGK it **worsened the allocation
among sites**, relative to the global prediction. Among all pairs there is
no consistent improvement in the near/far ωC ratio. The N-only urn with
the shared second moment gives the following results.

| Protein | Measure | Uncorrected | Intercept | Constant | Global | Contacts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEPC | Pooled near/far ratio | 1.667 | 1.807 | 1.827 | 1.732 | 1.704 |
| PGK | Pooled near/far ratio | 1.546 | 1.594 | 1.613 | 1.542 | 1.500 |
| PEPC | Within-fold log contrast | 0.311 | 0.311 | 0.323 | 0.276 | 0.262 |
| PGK | Within-fold log contrast | 0.507 | 0.507 | 0.507 | 0.476 | 0.451 |
| PEPC | Allocation gain × 1,000 | 0 | 0 | 27.98 | 28.69 | 30.42 |
| PGK | Allocation gain × 1,000 | 0 | 0 | 63.99 | 64.10 | 46.80 |

Each calibration fold has its own background. Even changing just its scale
can move a pooled distance contrast if the near and far bins contain different
proportions of held-out folds. For a follow-up [stratified analysis](stratified.py)
aggregate N and S in those two bins within each fold. Fit the N proportion
among N and S with log(ECN/ECS) as an offset, a separate intercept per fold
and a common coefficient for the near bin. Fit this as a descriptive equation
on fractional counts. Profile out the intercepts by matching the N total
in each stratum. A different overall multiplier per fold cancels exactly.

Only 12 of 15 PEPC folds (3,329 of 3,803 near or far pairs) and 9 of 15
PGK folds (524 of 724 pairs) support this comparison. The strata and weights
differ from the full pooled comparison. In particular, these conditional
results do not reverse the original pooled findings. The [gene summaries](development_genes.tsv),
[coefficients](development_coefficients.tsv) and [within-fold results](development_stratified.tsv)
also cover the codon model and terminal pairs. A separate terminal-only
calibration estimates rates either on all background branches or just on
internal branches, to check dependence on reusing calibration tips.

Run after preparing the [enzyme-panel inputs](../ancestral_enzymes/README.md)
and defining the same work directory. The control run reuses the bundled
PEPC and PGK fits. The full enzyme run also creates the original holdout
tables if absent. Use fresh directories for a new analysis.

```sh
python reports/ancestral_coupling/empirical.py "$work/controls" "$work/controls" "$work/gene-controls" --controls
python reports/ancestral_coupling/empirical_scores.py "$work/gene-controls" "$work/development" --controls
python reports/ancestral_coupling/stratified.py "$work/gene-controls" "$work/development/stratified.tsv" --controls
python reports/ancestral_coupling/empirical.py "$work/fits" "$work/predictions" "$work/coupled"
python reports/ancestral_coupling/empirical_scores.py "$work/coupled" "$work/enzymes"
python reports/ancestral_coupling/stratified.py "$work/coupled" "$work/enzymes/stratified.tsv"
```

The [new projections](apply_model.py) reproduced the stored reference
predictions on eight pilot alignments, four each with single-rate and
four-rate fits. [reconstruct.py](reconstruct.py) uses new simulated data
and four-rate fits, one thread per IQ-TREE and CSUBST process. Use
`--resume` with matching settings to continue a partial panel.

```sh
python reports/ancestral_coupling/check_simulation_scores.py
python reports/ancestral_coupling/reconstruct.py "$work/four-rates" --jobs 3
python reports/ancestral_coupling/simulation_scores.py "$work/four-rates" "$work/four-summary"
```

[simulation_scores.py](simulation_scores.py) uses the same whole-seed
resampling as the single-rate study. In `errors.tsv`, negative paired
changes favor the contact model for that baseline. In `scores.tsv` a
positive change favors contacts. Count scores include predicted N mass.
Normalized scores condition on the total N matches in the focal set.
Allocation scores condition on each pair's total and evaluate the
distribution over sites. The latter two remove different amounts of
information. All three report natural log gains per reconstructed N
match, summing over valid seeds before division. None of these scores
uses the generating means as observations. The distinct error analysis
uses generating means to define the target.

## Recovery after four-category reconstruction

All 384 [specified fits](PROTOCOL.md#four-category-panel-size)
completed on macOS arm64 with CSUBST 1.19.14 (b058daa), Python 3.12.15,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and IQ-TREE 3.1.4.
Four duplicate fits from the parallel calculation reproduced every
stored array. Each unique case enters once. The 32 paired seeds per
scaffold differ from the [single-rate experiment](../ancestral_transfer/README.md).
The four-category experiment reuses its scenarios, branch selection
and bootstrap procedure. The later [paired refits](../ancestral_pair_traits/REFITS.md)
use a different design and exclude sister pairs.

### Spatial coupling in the background

The table shows mean absolute error of the log near/far contrast
against its generating value with fitted-distance quartiles.
The columns after the reference use the bounded destination model.
N2 is the second-moment N-only urn.

| Scaffold | Reference | Uncorrected | Constant | Global | Contacts | Sequence | Shuffled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEPC | N2 | 0.3559 | 0.3606 | 0.3308 | 0.3278 | 0.3281 | 0.3309 |
| PEPC | Codon | 0.3736 | 0.3747 | 0.3264 | 0.3285 | 0.3260 | 0.3275 |
| PGK | N2 | 1.0944 | 1.0957 | 1.0803 | 1.0789 | 1.0754 | 1.0795 |
| PGK | Codon | 1.1361 | 1.1334 | 1.1188 | 1.1196 | 1.1186 | 1.1191 |

The contact model on N2 reduced error relative to constant agreement
by 0.03281 [0.01298, 0.05055] and 0.01675 [0.00023, 0.03190].
Relative to global agreement the reductions were only 0.00300
[0.00027, 0.00565] and 0.00138 [−0.00184, 0.00450]. With the true
distances the latter comparisons gave 0.00218 [−0.00070, 0.00473]
and −0.00127 [−0.00468, 0.00187]. Neither codon comparison favored
contacts in the fitted-distance table. The PEPC gain on N2 was
similar when dependency was generated by random neighbors.

Under N2 the contact prediction improved the N log score per match
over the uncorrected model by 0.08116 and 0.11489. Conditioning on
the focal N total left gains of 0.00113 and −0.00039. Relative to the
bounded global predictor, normalized score changes were 0.00017 and
−0.00048 and conditional site allocation changes were −0.00097 and
−0.00220. Much of the original score gain came from changing scale.

### Identical focal tips, different generating backgrounds

Compare the `signal` arm to `drift`, using the same focal sequences
in each pair. The target log shifts in overall level were 0.195 for
PEPC and 0.364 for PGK. The target log near/far shifts were 0.350
and 0.312. Percentages below refer to recovery of the pooled excess
on the ratio scale. The two right columns show log shifts.

| Prediction | Level recovered, PEPC | Level recovered, PGK | Near/far, PEPC | Near/far, PGK |
| --- | ---: | ---: | ---: | ---: |
| N2 | 7.3% | 9.7% | 0.020 | 0.022 |
| N2 contact decay | 7.3% | 9.7% | 0.054 | 0.030 |
| N2 global decay | 6.7% | 9.6% | 0.293 | 0.076 |
| N2 scaled global decay | 101.1% | 96.5% | 0.295 | 0.066 |
| N2 bounded contacts | 54.9% | 79.7% | 0.036 | 0.037 |
| Codon bounded contacts | 99.9% | 91.7% | 0.039 | 0.030 |

The paired interval for the contrast shift with N2 bounded contacts
was [0.018, 0.054] on PEPC and [−0.027, 0.107] on PGK. For N2 global
decay it was [0.247, 0.338] and [0.009, 0.149]. When comparing the
same signal arm to `rates`, which has different focal tips, N2 bounded
contacts gave 0.355 and 0.301. The difficulty is identifying whether
the focal excess reflects a shared background process. Adjusting the
overall scale can recover a pooled shift while missing the contrast.
The bounded structural model did not consistently improve on both
controls or identify the genuine contrast in this test.

[Accuracy](four_rate/accuracy.tsv) · [True distances](four_rate/generating.tsv) ·
[Errors](four_rate/errors.tsv) · [Scores](four_rate/scores.tsv) ·
[Paired shifts](four_rate/shifts.tsv) · [Decomposition](CHANNELS.md) ·
[Calibrated odds](ODDS.md)

## Holding the total expected N count fixed

For each prespecified set of scored pairs, multiply its corrected N
expectations by the ratio of the original sum to the corrected sum.
[rescale.py](rescale.py) does this separately for each holdout. This keeps
the four-count pooled ωC fixed. It uses the scored expectations only, which
already condition on branch event totals. It can change the pooled near/far
contrast across holdouts while preserving every within-fold contrast. With
just one fitted background it cannot change the near/far ratio relative to
the same correction without rescaling.

On the N second-moment baseline, [this exploratory version](development_preserved.tsv)
moved the PEPC ratio from 1.667 to 1.608 and PGK from 1.546 to 1.501.
The closest linear neighbors gave 1.611 and 1.517. In PGK the allocation
score remained lower for 3D than for linear or global neighbors. With the
codon model the changes in the ratio were less than 0.002 in magnitude.

## Using the posterior probability of ancestral agreement

[joint_context.py](joint_context.py) replaces the overlap of marginal
distributions by exact equality under the fitted codon tree. Conditional
on both state and rate class at the common ancestor, the two descendant
labels can be propagated along the two paths independently. For a node
that is itself the common ancestor its label is given by the codon-to-AA
membership matrix. Sum over the shared ancestor's joint state and rate
posterior once. This changes only the divergence feature. The observed
N and S counts remain the ordinary separate-edge estimates.

[Exhaustive enumeration](check_joint.py) verifies a three-state model,
both one-to-one and many-to-one labels, zero length, ambiguous observations,
missingness, three rate classes and varying block sizes. On supported
branch-pair sites the mean mismatch was 0.13695 by TV and 0.13745 by
joint probability in PEPC, 0.09031 and 0.09052 in PGK. Although individual
differences reached 0.508 and 0.424, the largest change of the [near/far
ratios](development_joint.tsv) in the development comparison was 0.00087
or less. The extra integration made little difference to this comparison.

```sh
python reports/ancestral_coupling/rescale.py "$work/gene-controls" "$work/preserved" --controls
python reports/ancestral_coupling/check_joint.py
python reports/ancestral_coupling/empirical.py "$work/controls" "$work/controls" "$work/tree-joint" --controls --joint-context
python reports/ancestral_coupling/empirical_scores.py "$work/tree-joint" "$work/joint-summary" --controls
```

## Bounded agreement on the 37 mammalian enzymes

[Per-gene predictions](enzyme_genes.tsv) · [Coefficients](enzyme_coefficients.tsv) ·
[Paired comparisons](enzyme_contrasts.tsv) · [Within-fold profiles](enzyme_stratified.tsv) ·
[Fixed-mass predictions](enzyme_preserved.tsv) · [Fixed-mass comparisons](enzyme_preserved_contrasts.tsv)

Of 555 background fits per model, the contact coefficient was at its
lower limit in 430 codon and one N second-moment fit. The rest were
interior. On the 144,039 clade holdouts the N second-moment model showed
a benefit from local variation in agreement relative to a constant.
It did not distinguish contacts from the same number of linear neighbors.
The table gives mean **gains from contacts** over each reference. Count
scores are per observed N match. The near/far column reports decreases
in absolute log ratio. Intervals resample 37 genes 10,000 times.

| Baseline | Reference | Count gain (95% interval) | Near/far gain (95% interval) |
| --- | --- | ---: | ---: |
| N second moment | Constant | +0.00245 [0.00149, 0.00356] | +0.02072 [0.01341, 0.02770] |
| N second moment | Global | +0.00052 [−0.00001, 0.00111] | +0.00531 [0.00133, 0.00943] |
| N second moment | Linear | −0.00010 [−0.00082, 0.00070] | +0.00010 [−0.00399, 0.00434] |
| N second moment | Shuffled | +0.00096 [0.00028, 0.00176] | +0.00823 [0.00398, 0.01281] |
| Codon | Constant | +0.00008 [−0.00002, 0.00020] | +0.00265 [0.00029, 0.00542] |
| Codon | Global | −0.00002 [−0.00008, 0.00002] | +0.00004 [−0.00075, 0.00084] |
| Codon | Linear | −0.00001 [−0.00004, 0.00003] | +0.00006 [−0.00044, 0.00059] |

Allocation gain over global was −0.00012 [−0.00149, 0.00119] for the N
second moment. Its odds score was defined for 34 genes because three
rounded S expectations were zero at positive S observations. See the
[precision check](../ancestral_enzymes/QUALITY.md) for this issue. Using
only internal branches to estimate rates and terminal background pairs
to fit the coefficient gave a count gain of +0.00027 over global and
+0.00014 over linear. The corresponding near/far gains were −0.00004
and −0.00092.

With the N second moment and the original mass restored separately
for each test fold, the near/far gain was +0.00381 over global and
+0.00031 [−0.00235, 0.00305] over linear. Within-fold comparison was
possible in 414/555 folds covering 59,610 of 72,031 near or far pairs.
The mean absolute log contrast was 0.41053 before correction, 0.41819
for global, 0.41365 for contacts and 0.41364 for linear neighbors.
Conditioning on fold membership changed the comparison with the
original expectations and again left contact and linear nearly tied.

```sh
python reports/ancestral_coupling/rescale.py "$work/coupled" "$work/preserved-enzymes"
```

## Posterior agreement on mammalian enzymes

[Agreement diagnostics](context_mismatch.tsv) · [Joint-context scores](context_genes.tsv) ·
[Within-fold estimates](context_within.tsv) · [Paired effects](context_comparisons.tsv)

The replacement of marginal overlap by tree-based posterior agreement
was numerically small after pooling. There were 60,828,139 supported
pair-site cells. Mean mismatch was 0.037088 by total variation and
0.037158 by the joint calculation. Individual differences could reach
0.494. The shared count projections, uncorrected predictions, constant
agreement, intercepts and scoreable strata were checked directly.
The 1,554 joint-context score rows were reproduced independently using
the ordinary panel summarizer.

For the bounded contact estimator with N second moment, the additional
near/far reduction from using joint context was 0.000096 [0.000056,
0.000142]. The within-fold reduction was 0.000072. The count gain was
+0.000004 [−0.000005, 0.000014]. Under the codon model the additional
near/far reduction was 0.000009 and count gain −0.000003. These results
refer only to changing the divergence predictor. The [joint observation
and expectation experiment](../ancestral_joint/README.md) addresses
different quantities.

```sh
d=reports/ancestral_coupling
python "$d/empirical.py" "$work/fits" "$work/predictions" "$work/enzymes-context" --joint-context
python "$d/compare_context.py" "$work/fits" "$work/coupled" "$work/enzymes-context" "$work/context-summary"
python "$d/empirical_scores.py" "$work/enzymes-context" "$work/contextcheck"
cut -f2- "$work/context-summary/genes.tsv" | cmp - "$work/contextcheck/genes.tsv"
```
