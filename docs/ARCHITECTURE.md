# Architecture

CSUBST is a staged command-line analysis pipeline. `csubst.cli` owns parsing and
dispatch. Each `main_*` module orchestrates one command, while numerical and I/O
work lives in focused modules such as `substitution`, `omega`, `foreground`,
`sequence_io`, and `resource_cache`.

CLI parent-parser factories own shared argument groups, and each command has a
registration function. `_build_parser` only composes those groups. `cli_io`
checks log/input path collisions before opening a log, including parse-error
paths, without importing numerical libraries. See [CLI_SAFETY.md](CLI_SAFETY.md)
for the observable failure behavior.

Dataset preflight and copying share the file plan in `main_dataset`; IQ-TREE
imports are deferred until provenance writing. `output_run` reserves a search
namespace before CLI logging and passes ownership to one analysis context.
Direct analysis callers acquire the same lock; nested searches cannot borrow it.

## Analysis context

Command arguments are validated by `param.get_global_parameters` and wrapped in
`runtime.RunContext`. Its immutable `config` view contains validated inputs;
derived arrays, tables, caches, and counters are written to `runtime_state`.
The combined mapping interface remains for compatibility. New stage boundaries
should accept `config_types.AnalysisConfig`, avoid introducing ad-hoc keys, and
place new keys in the appropriate grouped `TypedDict` first.

Parameter normalization is divided into ordered input, model, epistasis,
search, state, simulation, site, structure, execution, recoding, and output
stages. The entry point wraps the configuration only after all stages succeed.
Keep cross-stage dependencies explicit and preserve validation order when
moving rules. Type checking covers these boundaries and the new I/O/statistics
modules; it does not yet cover every historical context key.

## Statistics and rendering

`omega_statistics` owns array-only rates, dS calibration, empirical upper-tail
counts/p-values, and FDR. Its typed array inputs/outputs do not depend on the
pipeline context, I/O, or accelerator dispatch. `omega` retains null-model and
expected-count orchestration and re-exports the existing helper names.

`site_index` streams high-PP candidate tuples for batches of foregrounds.
`indexed_search` applies the ordinary count and ωC scorers and owns the
[maximum-K test and checkpoints](HIGHER_ORDER_SEARCH.md#site-indexed-search).
It shares the uniform non-overlapping clade sampler in `scan_permutation`
with scan. Expansion keeps its own foreground permutation algorithm.

`substitution_scan` supplies fixed eligibility/bin/group
constraints, reruns candidate discovery, and computes conditional tails;
`main_scan` writes the independent calibration JSON, including empty results.
See [SCAN_CALIBRATION.md](SCAN_CALIBRATION.md) for the null and failure contract.

`clade_index` stores preorder intervals and lazily produces the historical
breadth-first descendant listings. The scan sampler checks interval overlap
without materializing every clade. Leaf names retain their original order;
diagnostics and persistent topology/cache signatures keep their existing format.
Descendant listings have an 8 MiB cache which is omitted when workers are pickled.

Scan candidate event and endpoint-exposure caches live only in one fixed-fit
static context or one worker chunk, with separate 32 MiB/4,096-entry limits.
They are enabled for repeated assignment calibration, avoiding unused retained
vectors during single-pass discovery or a new fit in each parametric replicate.
Worker transport drops these caches; a new fit/filter/bootstrap creates a new
context. Assignment-dependent support, rates and candidate discovery are always
recomputed. Structure-weighting inner CV similarly reuses only fold-local priors
and interaction scores, bounded to 32 MiB, without sharing held-out responses.
The same limit includes cached log-priors, masks and held-out scoring summaries;
those summaries never contribute to a training prior or another fold.
Fixed-candidate calibration also prepares branch metadata columns and target/control
masks within one assignment. These borrowed columns and masks are discarded after
that assignment; different foregrounds never share their masks.
Its repeated posterior-event scores retain read-only branch vectors in the
existing event cache, including array/object sizes in its byte limit. Single-pass
and ordinary event callers still receive DataFrames, and vectors too large to
retain use that existing representation.
Fixed-candidate assignments prepare branch unions and optional sister controls
without display-only unit tables; observed output and full-scan discovery retain
their full unit metadata. Conservation annotations split the selected-tip copy
into site blocks targeting 16 MiB (at least one site), preserving tip summation order.

`site_tree_plot` owns tree/site selection, layout, labels, heatmaps, and figure
output for prepared site tables. `main_sites` retains data preparation,
structure integration, and command orchestration, and re-exports existing
rendering entry points. Shared lazy Matplotlib initialization lives in
`plotting`, so non-rendering commands still avoid importing the plotting stack.

All Matplotlib rendering entry points use `plotting.configure_text_rendering`
to select FreeType auto-hinting (`text.hinting="auto"`). This retains Helvetica
and the requested point sizes while avoiding a zero division in macOS Helvetica's
native hinting at small sizes under Matplotlib 3.11. Pixel-level text metrics may
still vary between Matplotlib/FreeType versions. Native hinting can be reconsidered
once this small-size font/interpreter failure is fixed and verified upstream.

## Acceleration

Six optional Cython modules accelerate combination generation, sparse tensor
construction, recoding, IQ-TREE parsing, and omega calculations. Python/NumPy
implementations are the correctness reference. The runtime modes are:

- default: use compiled modules when present and warn once on a failed fast path;
- `CSUBST_DISABLE_EXTENSIONS=1`: do not import compiled modules;
- `CSUBST_STRICT_EXTENSIONS=1`: re-raise a fast-path error, used by performance
  parity CI to prevent unnoticed slowdowns.

`--threads` controls process/task parallelism. `--blas_threads` independently
limits native BLAS/OpenMP threads per process and defaults to 1, preventing
multiplicative oversubscription.

Set backend environment variables before importing NumPy/SciPy. Accelerate uses
`VECLIB_MAXIMUM_THREADS`. Read-only numerical inputs stay read-only across
Python/Cython boundaries; input memoryviews should be `const` unless mutation
is part of the documented contract.

## Verification layers

Unit tests check module contracts, integration tests check pipelines, CLI tests
check entry-point and logging behavior, and parity tests compare implementations.
The full CI lane enforces branch coverage, a pure-Python lane validates source
archives without binaries, and versioned PGK/PEPC baselines detect numerical,
runtime, and peak-memory regressions. Cython sanitizer tests cover native memory
safety. See [../TESTING.md](../TESTING.md) for commands.


## Structure weighting

`epistasis.py` owns external-context validation, rooted clade partitioning,
blocked nested CV and conditional site probabilities. `omega.py` installs
those probabilities for urn/ASRV sn without reweighting full-data priors.
See [STRUCTURE_WEIGHTING.md](STRUCTURE_WEIGHTING.md) for the input contract,
scientific limits and independent simulator.
