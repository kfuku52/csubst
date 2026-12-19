# Can background branches identify the source of a distance trend?

The [protocol](PROTOCOL.md) fixes two distinct interpretations of the same
focal sequences. In one, increased convergence towards close relatives also
occurs in background branches. In the other, it occurs only on focal branches.
The calibration sees the background branch pairs when estimating the decay.
Both cases share the same endpoint sampling on focal branches. Reconstruction
from tips can still give different inferred counts.

## Generator checks

[The simulator](generator.py) uses the bundled PEPC and PGK trees, codon
frequencies and the earlier contact maps. The generating counts are integrated
over parental states. A spectral calculation using detailed balance matched
direct matrix exponentials at five distances for all ten rate matrices per
protein. The [checks](check_simulation.py) compare the generating means
against independent samples before ancestral reconstruction, using 512 seed
blocks per protein (100000–100511 and 102000–102511), each with nine arms.

| Protein | Setting | Expected N matches | Sample average |
| --- | --- | ---: | ---: |
| PEPC | Variable N rates | 56.35 | 56.30 |
| PEPC | Spatial background | 96.72 | 95.85 |
| PEPC | Drift or focal signal | 68.46 | 68.54 |
| PGK | Variable N rates | 7.54 | 7.56 |
| PGK | Spatial background | 13.69 | 13.40 |
| PGK | Drift or focal signal | 10.85 | 10.72 |

In the [72 cells](generator.tsv) defined by protein, scenario and quartile
of generating distance (numbered 0 to 3), the largest absolute discrepancy
in Monte Carlo standard errors was 2.88 for N and 1.62 for S. These cells
are correlated. All 1,024 drift/signal comparisons matched every focal
endpoint exactly. The checks also verify that coupling preserves event
indicators and that the spatial and non-spatial controls exclude adjacent
codons. This audit concerns the generator only.

## Reproduce

Use the environment from [CONTRIBUTING.md](../../CONTRIBUTING.md) with
IQ-TREE on PATH. The audit used the CSUBST Python sources at b058daa on
macOS arm64, Python 3.12.15, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and
ETE 4.4.0. Run from the repository root in a fresh directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
python reports/ancestral_transfer/check_simulation.py "$work/generator.tsv"
```
