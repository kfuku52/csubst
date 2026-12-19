# A shared destination component for ωC

[The estimator](coupling.py) increases the expected number of coincident
N changes only up to the maximum agreement between two conditional destination
distributions. Its weight is fitted from background pairs. The amount added
at a site depends on whether the ancestral residues around that site have
similar amino-acid distributions. See [the protocol](PROTOCOL.md) for the
equation, assumptions, paired controls and planned comparisons.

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
