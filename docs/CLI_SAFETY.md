# CLI inputs, logs, and failure status

`--log_file` is resolved inside `--outdir` when relative, or used as an absolute
path when supplied that way. Before opening or appending to it, CSUBST rejects
a collision with a file input. This includes symlink/hardlink aliases, inferred
IQ-TREE inputs, and errors encountered while parsing unrelated arguments. A
collision exits with status 2 and leaves the input unchanged. Use a separate
log filename; do not redirect the shell's stdout/stderr onto an input file,
because shell redirection happens before CSUBST can check it.

If the log path (including the default `<prefix>.log`) resolves to an existing
directory, `--outdir` itself, or any ancestor of `--outdir`, CSUBST exits with
status 2. For successfully parsed commands, this check runs before directory
creation. Nested log paths such as `logs/run.log` are valid.

For an explicit `--iqtree_state` or an inferred state, CSUBST also protects
the matching checkpoint and `<state-path>.csubst-manifest.json` from log and
output collisions. The expected checkpoint for `fit.state` is `fit.ckp.gz`.
For `fit.state.gz` (any case of `.gz`), CSUBST looks for `fit.state.gz.ckp.gz`
and `fit.state.gz.csubst-manifest.json`. In that case, preflight protects
`fit.ckp.gz` and `fit.state.csubst-manifest.json` only against overwrites.
CSUBST never uses these aliases as fallback inputs. A new IQ-TREE fit can
replace its own provenance manifest only if the destination does not alias
another protected input or the CLI log.

Before launching a direct IQ-TREE fit, CSUBST checks the `--prefix` destinations
(`.iqtree`, `.log`, `.rate`, `.state`, `.treefile`, and `.ckp.gz`). A fit can reuse
its own regular files. CSUBST rejects collisions with other protected inputs
or the CLI log, symbolic links, files with multiple hard links, and nonregular
files. Checkpoint cleanup applies only to `<prefix>.ckp.gz` and leaves
`<alignment>.ckp.gz` untouched. Joint and bridge observations, parametric
bootstrap, and models that require full precision retain the prefix checkpoint.

Before opening or appending to the log, `doctor`, `benchmark`, and
`benchmark-plot` check every report and the enabled output manifest.
Destinations must be absent or regular files. Directories, FIFOs, and
symbolic links (even dangling ones) are rejected. The log cannot alias a
report or sit below one, as in `--log_file csubst_doctor_summary.json/log.txt`.
Disabled outputs are ignored.

Dataset checks its generated files and provenance manifest before opening its log,
including with `--force yes` and on parse errors. Shared
output-path and TSV/manifest writers reject input/log aliases for dynamically
resolved outputs. A rejected destination exits with status 2.
Figure files and writable analysis caches use the same destination check.
Chimera attribute and amino-acid FASTA exports also reject input/log aliases.
The simulation's expected omegaC table is checked before the CLI opens its log.
The ProstT5/3Di state/VESM caches may update their own configured cache paths;
they still cannot overwrite another input or the CLI log, including through
symlink and hardlink aliases.

`search` and its alias `analyze` reserve `.csubst_search_history` and
`.csubst-locks` directly under `--outdir`. Keep logs outside both directories.
The log check ignores case for these two names and follows symbolic links.
A log also cannot replace or sit below a search table, the site index or
`<prefix>_search_run.json`. These checks use the literal output prefix and
cover every arity, even if the table is absent.

Before taking the lock or opening the log, search checks that existing tables
and the run record are regular files and that the two reserved directories,
if present, are directories. Symbolic links at these paths are rejected,
including dangling links. Regular tables may have other hard links unless
they alias an input or the log. A conflict exits with status 2 and names the
path. These checks also protect parse-error appends, although parsing can
already have created missing parent directories. Search rechecks the paths
under the lock without scanning the contents of history.

Search reruns preserve earlier tables in `.csubst_search_history/<run-id>/`
inside the output directory, including tables from arities no longer reached.
Unrelated files are left in place. `<prefix>_search_run.json` identifies the
current tables, archived paths, and `running`, `complete`, or `failed` status.
Only a `complete` run should be consumed as a finished analysis; partial tables
from a failed run remain available for diagnosis. History is retained until the
user removes it. Concurrent searches cannot write the same table namespace,
including through symbolic links to the output directory. The namespace lock
is acquired before opening or appending to the log and held through finalization,
so a rejected concurrent search leaves the active run's log and tables intact.

If setup fails before analysis starts, CSUBST removes a `running` record only
if it can verify that it belongs to this invocation. It restores the previous
tables before their run record and leaves occupied paths untouched, including
dangling symlinks. If a table cannot be restored, the old record and any
unrestored files stay in the rerun's history directory. Follow the recovery
steps below if rollback is incomplete.

After a forced stop or power loss, stop other writers and copy the entire output
directory, including its hidden history, before retrying. For a new analysis, use
a fresh output directory. To recover the previous result, find its `complete`
`<prefix>_search_run.json` in the output directory or in the interrupted
rerun's history directory. The history directory is named for the **rerun**;
the record inside describes the **previous** run. In a separate directory,
collect every filename listed in that record's `outputs`. Prefer the copy
beside the archived record. During an interrupted archive move, remaining tables
may still be in the original output directory. Only use those if no later run
has written there and you can establish they belong to the same run. Copy the
record last after checking the full list. If the record, a table, or its origin
is uncertain, rerun from the original inputs in a fresh directory.

Output manifests are refreshed after the CLI log closes, including on ordinary
command failures, so recorded file sizes describe the final files. A forcibly
terminated process cannot perform this finalization.

Trait labels remain unchanged in input tables and plot labels. Filenames use
percent encoding for unsafe characters: `C4/CAM` becomes `C4%2FCAM`, while a
literal `C4%2FCAM` becomes `C4%252FCAM`. Simple existing filenames are unchanged;
the encoding can be reversed with standard URL percent decoding.

FASTA readers and IQ-TREE site-count inference share one streaming parser.
Spaces, tabs, CRLF, and wrapped sequence lines do not add biological sites.
For plain files, gzip files, and text streams, a NUL in a header or sequence
raises an error with the source and physical line number. Site-count inference
stops after the first record, before validating the next header.
Tree-to-alignment mapping uses both complete headers and their first
whitespace-delimited identifiers. `doctor` uses the same matching rules and
streams the entire alignment, keeping full headers in input order, identifiers,
and distinct sequence lengths. It reports the first duplicate identifier only
if parsing succeeds. Duplicate identifiers are rejected instead of overwriting or
concatenating sequences. Exported alignments retain existing node names; unnamed
nodes use `csubst_branch_<branch_id>` with a numeric suffix on collision. Both
alignment exporters use the same rule and continue to exclude root records.

For plain and gzip paths, `sequence_io.write_fasta_records` and
`sequence_io.write_fasta_dict` check the destination against inputs and logs
protected by the active `output_safety.output_context`. They check before
reading records and again just before opening the destination to catch
symbolic or hard links created during iteration. Both writers interpret
relative paths from the working directory at call time, even if the iterator
changes directories.

Before writing each record, even to a stream, both writers reject NUL in
the header or sequence. They also reject `>` at the start of a sequence,
after CR or LF, or at the start of a wrapped line. Internal `>` is allowed.

For paths, the writers stage UTF-8 text in a buffered temporary file. Allow
temporary space for the full uncompressed output, even for gzip destinations.
If iteration, validation or encoding fails during staging, or staging is
interrupted, the writer leaves existing file bytes intact and creates no
destination file. This allows `iter_fasta_records(path)` to feed a rewrite
of the same unprotected path.

The final copy writes in place to preserve existing permissions and links.
It is not atomic. Once the destination opens, a failure can leave an empty
or partial file. Caller-owned text streams receive records directly, remain
open and may contain partial output after an error.

`benchmark --benchmark_keep_going yes` (the default) continues with remaining
configurations after a failed run. `no` stops at the first failure. In both
cases, the summary, per-run results, and failure logs are written before the
command exits with status 2 if any run failed. All-success benchmarks exit 0.
Automation should check the exit status and retain the summary for diagnosis.
On a rerun, earlier per-run logs are moved into
`runs/<configuration>/.csubst_benchmark_history/<run-id>/`. If archiving fails
or is interrupted, CSUBST restores moved logs and propagates interrupts.
If a new file blocks restoration, the earlier log stays in history.
If either log path is occupied, setup errors go to a fresh
`benchmark_setup_failed.<id>/` directory inside the run directory. The summary
and manifest point to those diagnostics.

Existing tables stay in place until search archives them at startup. A failed
configuration never counts an earlier table. If search returns an unreadable
`<prefix>_cb_2.tsv`, the summary retains elapsed time and reports empty metrics.
Each distinct log keeps the search output and gets one validation error.

Both `benchmark` and `benchmark-plot` treat a NUL byte anywhere in a table
as a read error, including in the header or an unused column. They check
the decompressed input and report the affected path. `benchmark` fails
that run with empty metrics. `benchmark-plot` skips the entire summary
and records its path in `skipped_summary_files` if it writes a report.

`benchmark-plot` protects discovered `*_benchmark_summary.tsv` files and
`*_outputs.tsv` manifests with a `benchmark_summary_tsv` row. It also protects
the summary named by that row, preferring an existing local `output_file` over
`output_path` when a benchmark has been copied. Discovery starts at
`--benchmark_dir` and stays in that directory with `--benchmark_plot_recursive no`.

If a manifest is unreadable, including because of invalid UTF-8, a NUL byte
or a TSV parsing error, `benchmark-plot` warns and skips it for aggregation.
It still protects the manifest and existing summaries named by complete
rows before the error. Do not rely on protection for paths in the damaged
row or later rows. A summary discovered by filename or through another
readable manifest still contributes to the plot.

`benchmark-plot` skips summaries with duplicate header names and reports the
file path and repeated names. `status` and `status.1` are distinct.
It also reports and skips the entire summary if a record has more fields
than the header, even if the extra field is empty after a trailing tab.
Quoted tabs and newlines stay within their field. Required fields must be
nonblank, but trailing optional fields may be omitted. The runs TSV and summary
JSON preserve labels such as `001`, `NA`, and `true` as text. If no readable
summaries remain, the command fails.

Before opening the log, even to append a parse error, CSUBST checks the log,
runs TSV, summary TSV and JSON, overview figure, and enabled output manifest
for input aliases. Plot outputs must also be separate from the log. A collision
exits with status 2 and leaves earlier logs and reports intact. Use a different
`--outdir` or `--output_prefix` if the plot manifest would replace a benchmark
manifest. A rerun can replace its own valid plot manifest.

`doctor` and `benchmark` stage the summary TSV and JSON together, including
when checks or runs fail. `benchmark-plot` also stages the runs TSV and the
PDF, PNG, or SVG overview, rendering parameter values and metric labels as
literal text. All three commands recheck destinations and input/log aliases
before publication. A preparation error or keyboard interrupt removes staged
files and leaves earlier reports and the manifest intact. Forced termination
can leave temporary files behind. The CLI log is separate.

Each report is replaced atomically, separating any previous hard links.
Existing reports retain their permissions and new ones follow the process
umask. The enabled manifest is written afterward with final file sizes.
There is no rollback across files. A failure during replacement can leave
a mix of old and new reports or an outdated manifest.

For `inspect --plot_state_aa` and `--plot_state_codon`, use `no` or `0` to disable
plots and `all` to plot every site. Site numbers start at `1` in the unfiltered
alignment. Use `1` for the first site, `1,3` for separate PDF pages, or `1-3`
to concatenate sites 1 and 3 on one page. Spaces around numbers are allowed.
Repeated sites appear once, in the order first requested. Negative numbers,
missing entries, mixed separators, and `yes` are invalid.

State-tree PDF names such as `csubst_state_aa_1,3.pdf` stay unchanged up to
255 filesystem bytes, including `.pdf` and excluding the directory. For longer
names, `inspect` replaces the site list with `pages_sha256-<digest>` or
`concat_sha256-<digest>`. The 32 hexadecimal digits come from a SHA-256 hash
of the output prefix, encoded trait, state mode, rendering form and full ordered
selector. If needed, the filename omits the trait and then the prefix to fit.
Page order and titles stay unchanged.
The optional output manifest records the actual PDF paths and full normalized
`plot_state_aa` and `plot_state_codon` selectors.

When `inspect` streams selected-site plots with `--substitution_posterior marginal`,
it validates IQ-TREE `.state` rows at every site before writing branch tables,
alignments, or plots. Node names such as `001` and `NA` are literal. Each loaded
node must have one row per site with the expected number of probabilities.
Both the state tensor loader and streamed `inspect` require one number per
tab-delimited probability field, including for missing states. Surrounding
spaces and scientific notation are valid. Empty fields, extra fields and
multiple numbers in one field cause an error with the input line number.
For known states, probabilities must be finite, nonnegative and sum to 1 within 0.001.
States `?` and `???` are treated as missing and their probabilities are cleared.

`inspect` leaves legacy plot directories and older state PDFs in place.
When a tree/site category table is disabled, `sites` leaves an existing table
untouched and omits it from the current output manifest.

`sites` keeps job directory names up to 255 UTF-8 bytes. Longer names become
`csubst.branch_id.sha256-<digest>` for intersection jobs or
`csubst.set.sha256-<digest>` for set jobs. The digest is the first 32 hex digits
of SHA-256 over the full original UTF-8 basename, including the output prefix
and, for set jobs, the statistic and canonical expression label. Only the
directory name changes. The optional manifest retains all selected branch IDs.
Consumers can predict intersection names with
`csubst.site_output.intersection_job_dirname` using the comma-separated integer
IDs in the order supplied to CSUBST.

## Input paths and bundled examples

Relative alignment, tree, foreground, and `--iqtree_outdir` paths are resolved
from the working directory, independently of `--outdir`. The default IQ-TREE
directory is `csubst_iqtree`; changing the analysis output directory does not
move the fitted inputs.

`--rooted_tree_file`, `--fg_trait_tree`, and explicit `--iqtree_treefile` paths
accept regular UTF-8 Newick files or symlinks to them. A `.gz` suffix (any
case) selects gzip compression. CSUBST checks the gzip stream through its
trailer and parses the decoded text directly, even if it matches a filename.
The Python helpers `ete.write_tree` and `tree.write_tree` also compress output
paths ending in `.gz`. Both writers follow output symlinks and require an
existing parent directory. They check for input and log aliases, stage the
file in that directory, and replace it atomically after a successful write
and close. An existing target must remain the same writable regular file.
Other hard links keep their original contents.
A compressed rooted tree works with ordinary IQ-TREE inference and refitting.
Generated IQ-TREE filenames stay unchanged.

To reuse a compressed `--iqtree_treefile`, supply `--iqtree_state`,
`--iqtree_rate`, `--iqtree_iqtree`, and `--iqtree_log` from the same fit and
leave `--iqtree_redo no`. CSUBST rejects partial sets and forced refits with
a compressed fitted tree because the labels and lengths could belong to
different states. A 3Di benchmark can reuse that fit only when
`--full_cds_alignment_file` and `--alignment_file` refer to the same file.
For a new fit, omit all five intermediate file options.

If `--rooted_tree_file` is missing, non-regular, unreadable, empty, or malformed,
`search` exits with status 2. `doctor` records path failures under `tree_path`, read and
parse failures under `tree_parse`, and root checks under `tree_rooted`.

Read and parse errors include the option, path, and cause. The IQ-TREE tree can have
more than two top-level branches before CSUBST transfers the root.

CSUBST reads sequence names and regular expressions as text in the second
column of `--fg_format 1` and the first column of `--fg_format 2`. Names such
as `001`, `NA`, `null`, `1e3`, and `True` keep their spelling. Empty names
are invalid. In lineage columns, zero and missing values still mean background.
Both formats keep large integer IDs distinct, including signed and unsigned
64-bit IDs in columns with blanks or `NA`.

Both formats reject NUL bytes anywhere in the foreground text, including
after decompression. The two literal characters `\0` are allowed. If a file
contains NUL bytes, check its encoding and export it as UTF-8 text. `doctor`
records NUL bytes and invalid or truncated gzip input as `foreground_parse`
failures and writes its reports.

For `--fg_format 2`, the first column can have any heading, such as `taxon`.
CSUBST calls it `name` internally. Each remaining column needs a unique,
nonblank trait name. Only the exact spelling `name` is reserved. Labels such
as `NA`, `001`, and `x.1` keep their spelling. CSUBST rejects ambiguous headers
and rows wider than the header before matching names. `doctor` records these
errors as `foreground_parse` and writes its reports.

Foreground selection and `doctor` require each regular expression to match
the entire tree leaf name. For example, `A|B` matches only `A` and `B`, and
`(?i)a` matches either `A` or `a`. Overlapping patterns in one lineage select
each leaf once.

`dataset --name PGK` writes `alignment.fa.gz`, `tree.nwk`, `foreground.txt`,
and bundled IQ-TREE intermediate files with a provenance manifest. Repeating
it in the same directory refuses existing destinations unless `--force yes`
is supplied. Even with `--force yes`, `dataset` stops before copying any files
if a destination, including the provenance manifest, has multiple hard links.
This is different from the search history behavior above.

After parsing succeeds, `dataset` checks paths before opening the log or
creating directories. If a directory would conflict with the log or a planned
file (including the manifest), or an existing file blocks `--iqtree_outdir`,
the command exits with status 2 even with `--force yes`. Nested logs are
allowed inside `--iqtree_outdir` when they avoid those conflicts.

`dataset` stages each copy in its destination directory, rechecks the
destination, and atomically replaces it only after the copy succeeds.
Even with `--force yes`, replacing a copied file requires write access
to that file as well as its directory.
An interrupted copy leaves that destination absent or preserves its previous
contents. Earlier copies stay in place if a later copy or the manifest fails.
The checks do not lock the directory against concurrent writers. Generated
FASTA gzip headers use the original filename and a zero timestamp.

For analysis, each existing explicit or inferred IQ-TREE input (`.iqtree`,
`.log`, `.rate`, `.state`, `.treefile`) must be a regular file or a symlink to
one. CSUBST rejects directories, FIFOs, and other nonregular inputs before
reading the fit or starting a new one, even if another file is missing.
`--iqtree_redo yes` forces a new fit and skips this input check. Output
destination checks still apply.

CSUBST streams a `.gz` alignment through its final checksum before reusing a fit
or checking the IQ-TREE executable, even with missing files or `--iqtree_redo yes`.
If the gzip stream is damaged or an existing `.gz` file cannot be read,
the analysis exits with status 2, reports the path and cause, and leaves existing
IQ-TREE files untouched. The shared FASTA reader names the path on gzip
corruption and propagates ordinary I/O errors unchanged.

If CSUBST encounters gzip corruption while reading an IQ-TREE `.state.gz`
header or streaming its rows, the CLI reports the path and cause and exits
with status 2. Header-only reads do not scan the rest of the file.

Direct 3Di reconstruction matches each `Node` in a `.state` file literally,
including names such as `001` and `NA`. Only internal nodes receive ancestral
probabilities. Tip observations come from the alignment. CSUBST reports the
file path and cause for NUL bytes, rows with fewer or more fields than the
header, and corrupt gzip data.

When reading an IQ-TREE checkpoint (`.ckp.gz`) for a fitted codon model,
hybrid omega audit, or direct 3Di model, the CLI reports the path and cause
of gzip corruption and exits with status 2. This includes zero-byte files.

Missing IQ-TREE files trigger a new fit. Reuse of inferred files requires a compatible
provenance manifest and model. Supplying all five `--iqtree_*` files
explicitly uses their reported model without requiring a provenance manifest.

IQ-TREE `.rate` files need a tab-separated header with one `Site` column and
`Rate`, `C_Rate`, or both. CSUBST ignores case and surrounding spaces when
matching these names and rejects duplicates, NUL bytes, and rows with fewer
or more fields than the header. Extra columns are allowed. Rows can appear
in any order and must cover each alignment site exactly once. Errors identify
the file and cause. CSUBST uses `Rate` when present and falls back to `C_Rate`.
A valid header alone still gives unit rates unless the fitted model and
urn options require site-rate rows.

`search` (including `analyze`) and `benchmark` request `ECMK07_GY0K+F+R4`
by default. To reuse a compatible inferred fit from an earlier version or
from `dataset` made with `ECMK07+F+R4`, select that model explicitly. To reuse
a new default `search` fit in another subcommand such as `sites`, pass
`--iqtree_model ECMK07_GY0K+F+R4` and use the same `--iqtree_outdir`.
For the search default, CSUBST checks inferred fits whose nonsynonymous
multiplier remains at 1. A verified likelihood improvement can trigger a
frequency-floor refit. CSUBST stages the fit and publishes the accepted files
before writing their provenance manifest. A failed refit leaves the previous
files in place. Explicitly supplied bundles are used as provided unless a
refit is requested. Keep the matching checkpoint and verbose IQ-TREE log.

If `--alignment_file` is omitted or blank, `doctor` records an `alignment_path`
failure and continues independent checks, including explicit IQ-TREE inputs.
IQ-TREE paths that need the missing alignment for inference are marked `skip`.
After writing the TSV and JSON summaries and any enabled manifest, `doctor`
exits 2 for this failure at the default `error` level or at `warning`.
`--doctor_fail_level never` records the same failure and exits 0.

`doctor` checks the IQ-TREE executable by default even when a bundled fit can
be reused. The executable selected by `--iqtree_exe` must exit successfully
with `--version` and print an IQ-TREE banner identifying version 2.0.0 or
later on stdout or stderr. To check existing inputs only, use
`--check_iqtree_exe no`. This leaves the ability to refit unverified.

`sites` uses `--branch_id` for intersection and lineage. Spaces around IDs are
allowed, but leading, trailing or consecutive commas create invalid empty
entries. IDs must fit in a signed 64-bit integer. The same limit applies to
`--mode set` expressions, which supply their own IDs and ignore `--branch_id`.

The `sites` command does not accept `--foreground`. To select foreground
combinations from search results, use `--branch_id fg` and supply
`--cb_file csubst_search/csubst_cb_2.tsv` for the default search layout. The
`--cb_file` default is `csubst_cb_2.tsv` in the working directory.

For `--branch_id fg`, any `is_fg*` column can select a row with `Y`, `yes`,
`true`, `T`, or `1` (case-insensitive, ignoring surrounding whitespace).
Blank, omitted, and `NA` flags count as false. The TSV may omit trailing
optional fields, but rows cannot exceed the header width and column names
must be unique. Each selected row must give distinct, integer-like IDs for
known non-root branches in all `branch_id_*` columns. Jobs follow file order
and IDs follow column order.

Use UTF-8 for `--cb_file`. A leading BOM is allowed. With `--branch_id fg`,
`sites` reports the physical line of a NUL byte anywhere in the decompressed
TSV, including unused fields and unselected rows. For NUL bytes, missing or
unreadable local files, invalid UTF-8, or corruption reported by gzip, bzip2,
XZ, ZIP or tar readers, `sites` names `--cb_file` and the path and exits with
status 2. ZIP archives must contain exactly one member. XZ input requires
Python's optional `lzma` module.

## Local structure searches

`--database_search local` runs the sequence search for `sites --pdb besthit`
or `search --epistasis_pdb besthit` on the machine running CSUBST. Supply the
local database prefixes needed by your chosen providers using `--blastp_db`
and `--mmseqs_db`. Relative prefixes are resolved from the starting working
directory.

The query is neither submitted to a remote sequence-search service nor written
to the CSUBST log. An empty result can advance to the next configured provider
in local mode. A failed local search exits with an error. Structure retrieval
and annotation can still make online requests using public hit identifiers.
During a single `sites` run, jobs with identical queries and search settings
reuse local hit lists in memory.

## Model resource checks

The CSUBST cache root may be a symlink. Each managed resource needs a valid
`csubst-resource.json` that stays the same regular file while CSUBST reads it.
Symlinks, named pipes (FIFOs), and unreadable or malformed manifests make the
resource unavailable. CSUBST refreshes it unless `--no_download yes` is set,
in which case the local check fails.

`download --resource vesm-35m` always checks file sizes and SHA-256 hashes;
`--no_download yes` also rejects missing or corrupt local files without a
replacement download. ProstT5 checks that the tokenizer/model can load locally,
which is an availability check rather than a CSUBST SHA-256 guarantee.

The old `--verify` option is deprecated. VESM accepts it with a warning, and
`--verify no` does not disable mandatory verification. Requesting
`--verify yes` for `prostt5` or `all` exits 2 before preparing any resource.
This also applies to `prostt5-cnn`, whose encoder uses the ProstT5 loading
contract. Its CNN head and all `esm3di-35m` files are always SHA-256 checked;
`esm3di-35m` accepts the deprecated verification flag without disabling checks.
For local-only checks, omit `--verify` and use `--no_download yes`.

VESM weights use the CSUBST cache. ProstT5 weights instead use Hugging Face's
cache or `--prostt5_local_dir`; the CSUBST cache contains its download lock,
not those weights. See the [download guide](https://github.com/kfuku52/csubst/wiki/csubst-download)
for offline preparation.

The new encoder resources use the CSUBST cache under `models/3di`. Predictor
identity is included in both sequence and derived state-cache keys. The
backend-neutral `--sa_no_download`, `--sa_cache` and `--sa_cache_file` aliases
retain the original `--prostt5_*` destinations and file-collision checks.
