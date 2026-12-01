# Site-summary performance in CSUBST 1.19.6

Compared with `d585967c5980bf8ca5d0004dc6da17667cc7f63c` (1.19.5).
The `sites` command can process multiple branch combinations in one invocation.
The new version computes the all-tip gap rate and the two tree-wide substitution
counts once per invocation. Each combination still gets its own target gap rate
and branch-specific statistics. The `search` command now merges the synonymous
and nonsynonymous site tables only when writing `s.tsv`.

## Workloads

Apple M2 Max, macOS 27.0.1 arm64, CPython 3.12.15, NumPy 2.5.5, SciPy 1.18.1,
pandas 3.1.2 and ETE4 4.4.0. Both source snapshots used the same environment
and compiled extensions. Runs were sequential. BLAS, OpenMP and CSUBST each
used one thread. Each CLI invocation started a fresh process in an empty
directory. Each dataset, command setting and version had one warmup, followed
by five measured runs alternating which version ran first in each pair.

The inputs were copies of the bundled PGK (33 tips, 417 codons) and PEPC
(71 tips, 971 codons) datasets, with the existing IQ-TREE fits. The following
commands show the common inputs and the settings that varied. Run each CLI in
a separate empty directory with `DATA` pointing to those copied inputs.

```bash
dataset=PGK  # Repeat with PEPC.
alignment="$DATA/$dataset.alignment.fa"
common=(--alignment_file "$alignment" --rooted_tree_file "$DATA/$dataset.tree.nwk"
        --iqtree_treefile "$alignment.treefile" --iqtree_state "$alignment.state"
        --iqtree_rate "$alignment.rate" --iqtree_iqtree "$alignment.iqtree"
        --iqtree_log "$alignment.log" --iqtree_model ECMK07+F+R4
        --threads 1 --random_seed 1 --float_digit 12)
export CSUBST_STRICT_EXTENSIONS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
python -m csubst search "${common[@]}" --s no  # Repeat with --s yes.
python -m csubst sites "${common[@]}" --branch_id fg --cb_file "$DATA/$dataset.20.tsv" \
    --site_summary_plot no --tree_site_plot no --site_state_plot no
```

The one-job case uses the first branch pair from the baseline search output.
For 20 jobs, use rows `i * (row_count - 1) // 19` for `i = 0..19`, indexed
from zero in original output order. Copy the two branch ID columns to the
input TSV and set `is_fg=Y` on those rows. This selects a reproducible batch
and does not label a biological foreground. Rendering time is outside this test.

## Results

Values are medians of five measurements. CPU includes user and system time. Peak RSS is
the CLI process high-water mark reported by macOS. The last column counts
pairs in which the new version finished sooner. [All warmups and measurements](runs.tsv).

| Dataset | Command | Wall, old → new (s) | CPU, old → new (s) | Peak RSS, old → new (MiB) | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| PGK | sites, 1 job | 1.513 → 1.241 | 1.360 → 1.233 | 201.9 → 200.9 | 3/5 |
| PGK | sites, 20 jobs | 3.249 → 3.274 | 3.099 → 3.035 | 288.1 → 288.6 | 3/5 |
| PGK | search, --s no | 1.689 → 1.847 | 1.620 → 1.715 | 213.2 → 217.0 | 2/5 |
| PGK | search, --s yes | 1.780 → 1.718 | 1.709 → 1.659 | 212.7 → 212.1 | 2/5 |
| PEPC | sites, 1 job | 2.302 → 2.462 | 2.248 → 2.295 | 361.3 → 360.3 | 3/5 |
| PEPC | sites, 20 jobs | 6.459 → 7.015 | 5.851 → 6.123 | 501.8 → 503.8 | 2/5 |
| PEPC | search, --s no | 3.967 → 4.034 | 3.914 → 3.948 | 392.7 → 393.8 | 3/5 |
| PEPC | search, --s yes | 4.073 → 3.960 | 4.008 → 3.933 | 398.1 → 393.5 | 3/5 |

The five-run comparisons do not establish a whole-command speedup or a
reduction in peak RSS. The PEPC 20-job wall median rose by 8.6%.
The new run finished sooner in two of the five paired comparisons.

Across the 96 runs, each workload reproduced its baseline scientific tables at
12 output digits, including
column order, row order and missing values. Output checks also compared the
endpoint model JSON, output lists and manifest contents after accounting for
elapsed time, run IDs, timestamps, absolute run directories and the size of
the manifest itself. PGK also matched for 20 jobs with invariant-tip sites
removed, for legacy marginal posteriors and for standalone filtered site-table
output with `--cb no --s yes`.

## Cost of the changed operations

A separate PEPC run counted calls. For 20 jobs the all-tip gap calculation and
each of the two global site summaries went from 20 calls to one. The two-branch
target gap rate ran 20 times in both versions. Search performed the site-table
merge once with `--s yes` in both versions. With `--s no` it went from one
call to zero.

To time only those operations, the same PEPC commands were run in fresh
processes, alternating versions, once for warmup and five more times for
measurement. Python 3.12 local line events (`sys.monitoring`) sampled
`time.process_time_ns()` at the entry and exit of the affected statements.

- In `main_sites`, include leaf ID collection, the all-tip state selection and
  reduction, global S/N site counts, and attaching those three columns to the
  job table. This includes the old data-frame merges and the new site-index
  lookups. Exclude job-specific target gap calculations, combinatorial counts,
  rendering and I/O.
- In `_main_analyze`, include only the `merge_tables(sOS, sON)` statement.
  For `--s no` the new version never enters this interval.

| PEPC operation | 1.19.5 CPU ms, five runs | 1.19.6 CPU ms, five runs | Median, old → new (ms) |
| --- | --- | --- | ---: |
| Shared site summaries, 20 jobs | 86.187, 88.031, 106.858, 97.505, 80.322 | 9.243, 8.621, 8.301, 9.237, 8.516 | 88.031 → 8.621 |
| Site-table merge, --s no | 0.905, 0.978, 0.914, 0.874, 1.038 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.914 → 0.000 |

The reduction is measurable within the shared site summaries, which accounted
for a small part of the PEPC batch time. The eliminated search merge cost
about a millisecond on this input.

## Verification

The focused site, search and output-lifecycle selection passed 65 tests.
`make test` passed all 2,460 parallel-safe tests and five process tests.
`make lint typecheck` and `git diff --check` passed. The sdist and its
generated-C wheel passed the artifact and Twine checks. The non-editable
wheel passed `sites_parity_check.py --installed --numerical-only` for PGK
and PEPC using its bundled inputs. The Linux performance baseline was unchanged.
