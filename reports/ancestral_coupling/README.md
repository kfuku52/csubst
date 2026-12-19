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
