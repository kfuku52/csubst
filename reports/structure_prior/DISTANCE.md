# Does structural weighting flatten the distance trend in real ωC?

**The effect was small and differed between proteins.** In PGK the near/far
ratio fell from 1.4645 to 1.4476 with inverse-square weighted contact number
(WCN). In PEPC it rose from 1.6443 to 1.6458. Adding WCN reduced the
absolute log contrast by 3.04% in PGK and increased it by 0.18% in PEPC.
The larger change in both proteins came from estimating site rates using N
alone. A flatter curve cannot establish a more accurate ωC on real data.

![Pooled omega and percentage changes by parent distance](distance.png)

## Matched comparisons

Each entry is R, the pooled ωC in the nearest parent-distance quartile
divided by pooled ωC in the farthest. Values closer to one mean less
separation between the two bands. The columns within a row differ only in
the structural feature used to predict the N expectation.

| Protein | Training counts for N site rates | Uniform prior | 8 Å contacts | WCN |
| --- | --- | ---: | ---: | ---: |
| PEPC | N + S | 1.8016 | 1.7975 | 1.7951 |
| PEPC | N | 1.6443 | 1.6456 | 1.6458 |
| PEPC | N with second moment | 1.6669 | 1.6677 | 1.6675 |
| PGK | N + S | 1.6715 | 1.6693 | 1.6653 |
| PGK | N | 1.4645 | 1.4527 | 1.4476 |
| PGK | N with second moment | 1.5456 | 1.5315 | 1.5214 |

With N alone, WCN increased both near and far ωC by similar amounts in
PEPC (+0.61%, +0.51%). In PGK the far group moved more (+0.56%, +1.73%).
A static packing prior can move the level of the entire curve with little
change to its shape. The sample standard deviation of the four log ωC
values shifted from 0.20756 to 0.20789 in PEPC and 0.15800 to 0.15358
in PGK. The continuous slopes shifted from −0.4801 to −0.4802 and
from −0.4638 to −0.4483, respectively.

Changing from N+S to N with the same uniform shrinkage target reduced
|log R| by 15.5% and 25.7% in PEPC and PGK. This change in site-rate
estimation must be separated from the contribution of packing.
With N+S, WCN reduced |log R| by less than 1% in both proteins. Using
all training branches, including those scored, gave a similar small
WCN effect on the standard empirical_all urn (1.7464 to 1.7426 for PEPC,
1.7353 to 1.7304 for PGK). For context the unmodified codon model gave
R = 0.8179 for PEPC and 1.7651 for PGK on exactly the same pairs. Its
PEPC profile was nonmonotone. No structure prior was fitted to that model.

## Sensitivity to the branch sample

* Excluding distance zero, R changed with WCN from 1.6551 to 1.6566
  for PEPC and 1.4372 to 1.4200 for PGK. With only terminal pairs
  (2,415 and 528), the changes were 1.7397 to 1.7428 and 1.8100 to 1.7846.
* Drop each represented monophyletic subtree in turn, removing every
  evaluation pair touching it. Keep the original fits and quartile
  boundaries fixed. For the N prior, WCN reduced |log R| in 0/13 PEPC
  deletions and 9/9 PGK deletions. The fourteenth PEPC subtree contained
  an excluded root child and contributed no scored pair.
* Restricting N training to 12 branches, the mean of eight R values
  changed from 1.7773 to 1.7684 (PEPC) and 1.5623 to 1.5504 (PGK).
  WCN reduced |log R| in six and seven repeats. Including second moments
  gave reductions in four and five repeats. The repeats reuse the
  observations. These checks measure sensitivity and provide no
  independent sampling intervals.

## Design

The [structural prior study](README.md) describes the maps, eligibility,
model, folds and eight fixed subsamples. This analysis uses the same
PEPC and PGK codon alignments and their bundled ECMK07+F+R4 IQ-TREE
2.3.6 fits. CSUBST recomputed joint endpoints for both expectation
models. The N estimator held out the clade folds containing both members
of each pair. The common urn S expectation, ancestral reconstruction and
tree parameters still use all tips. The structural features use one
representative chain per family. No distance calibration was applied and
no parameter was selected by the amount of flattening.

For each protein, group the same 7,605 or 1,452 eligible pairs by
`dist_bl`, the [parent-to-parent path](../../docs/HIGHER_ORDER_SEARCH.md#measuring-distance-between-branches).
Keep ties together at the lower quartile and include sisters. Do not
filter on counts or individual ωC. In each group calculate
(ΣOCN / ΣECN) / (ΣOCS / ΣECS) for any2spe. Recompute quartiles for the
terminal and positive-distance subsets. As a separate continuous check,
fit an intercept and a distance slope to the log N/S odds, with
log(ECN/ECS) as offset and fractional OCN and OCS as the two count
weights. The slope is in log units per unit of branch length. Branch
pairs share branches, so treating the rows as independent for statistical
testing would be inappropriate.

[Summary](distance_summary.tsv) gives the four quartile estimates, R,
sample standard deviation of log ωC and descriptive slope. [Band counts](distance_quartiles.tsv)
give the distance ranges and all four pooled counts. [Subtree deletions](distance_deletions.tsv)
give the matched sensitivity analysis. The method names follow the
[previous report](README.md). NS_degree and NS_WCN retain N+S training
mass. The pooled_ prefix denotes fitting on all eligible training
branches. CLI and codon are the original empirical_all and codon_model
results restricted to the common evaluation pairs.

## Reproduction

Use the editable development environment from the repository root.
The run used CSUBST 1.19.14 based on ec691d4, Python 3.12.15, NumPy 2.5.5,
pandas 3.1.2, SciPy 1.18.1 and macOS 27.0.1 arm64. Only the included
feature tables and example datasets are needed. The first script copies
the inputs into a fresh temporary workspace and runs both search modes.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
work=$(mktemp -d)
python reports/structure_prior/distance.py "$work"
python reports/structure_prior/distance_summary.py "$work"
```

All four search runs completed. Counts and pooled ωC agreed with
[real.tsv](real.tsv) for both proteins and all repeats. Independent
pandas quartile aggregation reproduced all 342 contrasts and the slope
solver recovered a known slope on a synthetic count vector. The
full-training pair predictions also matched an independent replay exactly.

The focused source tests ran with `python -m pytest -q tests/unit/test_empirical_urn.py tests/unit/test_tree_core.py tests/unit/test_omega_epistasis.py tests/parity` (119 passed).
`make test-fast lint typecheck` passed (1,984 passed and six optional
tests skipped, four for torch and two for gemmi). This report adds no
production changes. Separate full integration, process, native, fallback
and installed-wheel lanes were outside this analysis.
