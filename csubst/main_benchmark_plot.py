import json
import os
import stat
from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd

from csubst import benchmark_inputs
from csubst import output_manifest
from csubst import output_safety
from csubst import runtime
from csubst import table
from csubst import tsv


_DEFAULT_METRICS = ["elapsed_sec", "hit_rows", "score_max"]
_REQUIRED_SUMMARY_COLUMNS = [
    "label",
    "expectation_method",
    "asrv",
    "nonsyn_recode",
    "sa_asr_mode",
    "pseudocount_mode",
]
_PARAMETER_COLUMNS = [
    "expectation_method",
    "asrv",
    "nonsyn_recode",
    "sa_asr_mode",
    "pseudocount_mode",
]
_PARAMETER_ORDER = {
    "expectation_method": ["codon_model", "urn"],
    "asrv": ["no", "pool", "sn", "each", "file", "file_each"],
    "nonsyn_recode": [
        "no",
        "3di20",
        "dayhoff6",
        "sr6",
        "kgb6",
        "sr4",
        "dayhoff9",
        "dayhoff12",
        "dayhoff15",
        "dayhoff18",
        "srchisq6",
        "kgbauto6",
    ],
    "sa_asr_mode": ["direct", "translate"],
    "pseudocount_mode": ["none", "symmetric", "empirical"],
}


def _split_csv_tokens(value):
    if value is None:
        return list()
    if isinstance(value, (list, tuple)):
        return [str(token).strip() for token in value if str(token).strip() != ""]
    return [token.strip() for token in str(value).split(",") if token.strip() != ""]


def _normalize_metric_list(value):
    metrics = _split_csv_tokens(value)
    if len(metrics) == 0:
        metrics = list(_DEFAULT_METRICS)
    dedup = list()
    for metric in metrics:
        if metric not in dedup:
            dedup.append(metric)
    return dedup


def _as_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    value_txt = str(value).strip().lower()
    if value_txt in ["y", "yes", "t", "true", "on", "1"]:
        return True
    if value_txt in ["n", "no", "f", "false", "off", "0", ""]:
        return False
    return bool(value)


def _collect_benchmark_summary_paths(root_dir, recursive):
    return benchmark_inputs.discover(root_dir, recursive).summaries


def _read_benchmark_runs(summary_path):
    try:
        # Read the header as literal data before pandas renames duplicates.
        # Its width also prevents extra first-record fields becoming an index.
        header = tsv.read_without_nul(
            summary_path, header=None, nrows=2, dtype=str, keep_default_na=False,
        ).iloc[0]
        duplicates = header[header.duplicated()].unique().tolist()
        if duplicates:
            raise ValueError(f"duplicate header names: {duplicates}")
        df = tsv.read_without_nul(summary_path, converters={"label": str})
    except tsv.NulByteError:
        raise
    except Exception as exc:
        raise ValueError("Failed to read benchmark summary {}: {}".format(summary_path, exc)) from exc
    if df.shape[0] == 0:
        raise ValueError("Benchmark summary had no data rows: {}".format(summary_path))
    missing_columns = [column for column in _REQUIRED_SUMMARY_COLUMNS if column not in df.columns]
    if len(missing_columns) > 0:
        raise ValueError(
            "Benchmark summary is missing required columns {}: {}".format(
                ",".join(missing_columns),
                summary_path,
            )
        )
    required_values = df.loc[:, _REQUIRED_SUMMARY_COLUMNS].astype(object).fillna("").astype(str)
    required_values = required_values.apply(lambda col: col.str.strip())
    blank_rows = required_values.eq("").any(axis=1)
    if bool(blank_rows.any()):
        raise ValueError(
            "Benchmark summary has blank required fields at row(s) {}: {}".format(
                ",".join([str(int(i) + 1) for i in np.where(blank_rows.to_numpy(dtype=bool))[0].tolist()[:10]]),
                summary_path,
            )
        )
    df.loc[:, "benchmark_summary_tsv"] = os.path.abspath(summary_path)
    df.loc[:, "benchmark_source_dir"] = os.path.dirname(os.path.abspath(summary_path))
    df.loc[:, "benchmark_source_name"] = os.path.basename(os.path.dirname(os.path.abspath(summary_path)))
    if "status" not in df.columns:
        df.loc[:, "status"] = "pass"
    return df


def _get_parameter_columns(runs):
    available = list()
    for column in _PARAMETER_COLUMNS:
        if column not in runs.columns:
            continue
        values = runs.loc[:, column].fillna("").astype(str).str.strip()
        if values.eq("").all():
            continue
        available.append(column)
    return available


def _get_metric_columns(runs, requested_metrics):
    available = list()
    missing = list()
    non_numeric = list()
    for metric in requested_metrics:
        if metric not in runs.columns:
            missing.append(metric)
            continue
        values = pd.to_numeric(runs.loc[:, metric], errors="coerce")
        if values.notnull().any():
            available.append(metric)
        else:
            non_numeric.append(metric)
    if (len(missing) > 0) or (len(non_numeric) > 0):
        message_bits = list()
        if len(missing) > 0:
            message_bits.append("missing columns: {}".format(",".join(missing)))
        if len(non_numeric) > 0:
            message_bits.append("non-numeric or empty columns: {}".format(",".join(non_numeric)))
        raise ValueError("Invalid --benchmark_plot_metrics: {}.".format("; ".join(message_bits)))
    return available


def _ordered_values(parameter, series):
    values = [str(value).strip() for value in series.fillna("").tolist() if str(value).strip() != ""]
    unique_values = sorted(set(values))
    preferred = _PARAMETER_ORDER.get(parameter, list())
    ordered = [value for value in preferred if value in unique_values]
    ordered.extend([value for value in unique_values if value not in ordered])
    return ordered


def _build_parameter_summary(runs, parameter_columns, metric_columns):
    rows = list()
    for parameter in parameter_columns:
        values = _ordered_values(parameter, runs.loc[:, parameter])
        for value_order, value in enumerate(values, start=1):
            is_value = runs.loc[:, parameter].fillna("").astype(str).str.strip() == value
            subset = runs.loc[is_value, :].copy()
            total_runs = int(subset.shape[0])
            pass_runs = int((subset.loc[:, "status"] == "pass").sum()) if "status" in subset.columns else total_runs
            fail_runs = int(total_runs - pass_runs)
            pass_subset = subset.loc[subset.loc[:, "status"] == "pass", :] if "status" in subset.columns else subset
            row = {
                "parameter": parameter,
                "value": value,
                "value_order": int(value_order),
                "total_runs": total_runs,
                "pass_runs": pass_runs,
                "fail_runs": fail_runs,
                "pass_rate": (float(pass_runs) / float(total_runs)) if total_runs > 0 else np.nan,
                "source_count": int(subset.loc[:, "benchmark_summary_tsv"].nunique()) if "benchmark_summary_tsv" in subset.columns else 0,
            }
            for metric in metric_columns:
                numeric = pd.to_numeric(pass_subset.loc[:, metric], errors="coerce")
                finite = numeric[np.isfinite(numeric.to_numpy(dtype=float))]
                row["{}_n".format(metric)] = int(finite.shape[0])
                if finite.shape[0] == 0:
                    row["{}_mean".format(metric)] = np.nan
                    row["{}_median".format(metric)] = np.nan
                    row["{}_min".format(metric)] = np.nan
                    row["{}_max".format(metric)] = np.nan
                else:
                    row["{}_mean".format(metric)] = float(finite.mean())
                    row["{}_median".format(metric)] = float(finite.median())
                    row["{}_min".format(metric)] = float(finite.min())
                    row["{}_max".format(metric)] = float(finite.max())
            rows.append(row)
    return pd.DataFrame(rows)


def _humanize_name(value):
    return str(value).replace("_", " ")


def _plot_parameter_overview(runs, parameter_summary, parameter_columns, metric_columns, out_file, plot_format):
    import matplotlib
    from csubst.plotting import configure_text_rendering

    with matplotlib.rc_context({"text.parse_math": False, "text.usetex": False}):
        configure_text_rendering(matplotlib)
        fig = _parameter_overview_figure(runs, parameter_summary, parameter_columns, metric_columns)
        fig.savefig(out_file, format=plot_format, dpi=200, transparent=False)


def _parameter_overview_figure(runs, parameter_summary, parameter_columns, metric_columns):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pass_runs = runs.loc[runs.loc[:, "status"] == "pass", :].copy() if "status" in runs.columns else runs.copy()
    n_rows = max(1, len(metric_columns) + 1)
    n_cols = max(1, len(parameter_columns))
    # Keep the report out of pyplot's registry and leave the caller's backend alone.
    fig = Figure(
        figsize=(max(4.2 * n_cols, 8.0), max(2.8 * n_rows, 4.0)),
        constrained_layout=True,
    )
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_rows, n_cols, squeeze=False)
    point_color = "#2a6f97"
    mean_color = "#111111"
    bar_color = "#7fb069"
    fail_color = "#d95d39"
    for col_index, parameter in enumerate(parameter_columns):
        param_summary = parameter_summary.loc[parameter_summary.loc[:, "parameter"] == parameter, :].copy()
        values = param_summary.loc[:, "value"].astype(str).tolist()
        x_positions = np.arange(len(values), dtype=float)
        ax = axes[0, col_index]
        ax.bar(
            x_positions,
            param_summary.loc[:, "pass_rate"].to_numpy(dtype=float),
            color=bar_color,
            edgecolor="black",
            linewidth=0.6,
        )
        fail_fraction = 1.0 - param_summary.loc[:, "pass_rate"].fillna(0.0).to_numpy(dtype=float)
        ax.bar(
            x_positions,
            fail_fraction,
            bottom=param_summary.loc[:, "pass_rate"].fillna(0.0).to_numpy(dtype=float),
            color=fail_color,
            alpha=0.35,
            edgecolor="black",
            linewidth=0.3,
        )
        for _, row in param_summary.iterrows():
            ax.text(
                float(row["value_order"] - 1),
                min(1.04, float(row["pass_rate"]) + 0.03 if np.isfinite(row["pass_rate"]) else 0.03),
                "{}/{}".format(int(row["pass_runs"]), int(row["total_runs"])),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0.0, 1.08)
        ax.set_title(_humanize_name(parameter))
        ax.set_ylabel("pass rate")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(values, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
        for row_index, metric in enumerate(metric_columns, start=1):
            metric_ax = axes[row_index, col_index]
            plotted_means = list()
            for value_index, value in enumerate(values):
                is_value = pass_runs.loc[:, parameter].fillna("").astype(str).str.strip() == value
                numeric = pd.to_numeric(pass_runs.loc[is_value, metric], errors="coerce")
                finite = numeric[np.isfinite(numeric.to_numpy(dtype=float))]
                if finite.shape[0] == 0:
                    plotted_means.append(np.nan)
                    continue
                if finite.shape[0] == 1:
                    x_jitter = np.array([0.0], dtype=float)
                else:
                    x_jitter = np.linspace(-0.18, 0.18, finite.shape[0])
                metric_ax.scatter(
                    np.full(finite.shape[0], float(value_index)) + x_jitter,
                    finite.to_numpy(dtype=float),
                    s=26,
                    color=point_color,
                    alpha=0.8,
                    linewidths=0.0,
                )
                plotted_means.append(float(finite.mean()))
            if any([np.isfinite(value) for value in plotted_means]):
                metric_ax.plot(
                    x_positions,
                    np.asarray(plotted_means, dtype=float),
                    color=mean_color,
                    linewidth=1.3,
                    marker="o",
                    markersize=3.0,
                )
            else:
                metric_ax.text(0.5, 0.5, "No pass data", ha="center", va="center", transform=metric_ax.transAxes)
            metric_ax.set_ylabel(_humanize_name(metric))
            metric_ax.set_xticks(x_positions)
            metric_ax.set_xticklabels(values, rotation=35, ha="right")
            metric_ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "benchmark overview: {} runs across {} benchmark outputs".format(
            int(runs.shape[0]),
            int(runs.loc[:, "benchmark_summary_tsv"].nunique()) if "benchmark_summary_tsv" in runs.columns else 0,
        ),
        fontsize=12,
    )
    return fig


@contextmanager
def _stage_report(publication, path, mode, **kwargs):
    """Close each writer now, but defer replacement until all four succeed."""
    try:
        permissions = os.stat(path).st_mode & 0o777
    except FileNotFoundError:
        permissions = None
    creation_mode = 0o666 if permissions is None else None
    fd, staged = publication.enter_context(runtime.atomic_output_file(path, creation_mode=creation_mode))
    with os.fdopen(fd, mode, closefd=False, **kwargs) as handle:
        yield handle
    if permissions is not None:
        runtime._set_staged_metadata(fd, staged, permissions)
    os.fsync(fd)


def _write_output_manifest(g, runs_tsv, summary_tsv, summary_json, overview_plot, manifest_path):
    manifest_rows = list()
    for output_path, output_kind in [
        (runs_tsv, "benchmark_plot_runs_tsv"),
        (summary_tsv, "benchmark_plot_summary_tsv"),
        (summary_json, "benchmark_plot_summary_json"),
        (overview_plot, "benchmark_plot_overview"),
        (g["log_file"], "benchmark_plot_log"),
    ]:
        output_manifest.add_output_manifest_row(
            manifest_rows=manifest_rows,
            output_path=output_path,
            output_kind=output_kind,
            base_dir=g["outdir"],
        )
    manifest_path = output_manifest.write_output_manifest(
        manifest_rows=manifest_rows,
        manifest_path=manifest_path,
        base_dir=g["outdir"],
    )
    print("Writing benchmark-plot output manifest: {}".format(manifest_path), flush=True)
    return manifest_path


def _checked_plot_paths(g, inputs, plot_format):
    write_manifest = _as_bool(g.get("output_manifest", True))
    suffixes = benchmark_inputs.plot_output_suffixes(plot_format, write_manifest)
    paths = [runtime.output_path(g, suffix) for suffix in suffixes]
    # Direct callers have no CLI output context. Check the entire set before
    # writing even the first table, including a late figure or manifest alias.
    protected = list(inputs.protected_paths())
    output_safety.check_destination(g["log_file"], protected)
    protected.append(("log --log_file", g["log_file"]))
    # Defer type errors so input and log collisions take precedence.
    nonregular = []
    for path in paths:
        try:
            output_safety.check_destination(path, protected)
        except OSError:
            # samefile cannot follow some links, such as symlink loops.
            if not os.path.islink(path):
                raise
            nonregular.append(path)
            continue
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            nonregular.append(path)
    if nonregular:
        raise ValueError(f"Benchmark-plot destination is not a regular file: {nonregular[0]}")
    if not write_manifest:
        paths.append(None)
    return paths


def main_benchmark_plot(g):
    g = runtime.ensure_output_layout(g, create_dir=False)
    benchmark_dir = benchmark_inputs.benchmark_root(g.get("benchmark_dir", "."))
    if not os.path.isdir(benchmark_dir):
        raise ValueError("--benchmark_dir was not found or is not a directory: {}.".format(benchmark_dir))
    recursive = _as_bool(g.get("benchmark_plot_recursive", True))
    plot_format = str(g.get("benchmark_plot_format", "pdf")).strip().lower()
    if plot_format not in benchmark_inputs.PLOT_FORMATS:
        raise ValueError('--benchmark_plot_format should be one of pdf, png, svg.')
    requested_metrics = _normalize_metric_list(g.get("benchmark_plot_metrics", ""))
    inputs = g.get("benchmark_plot_inputs")
    if inputs is None:
        inputs = benchmark_inputs.discover(benchmark_dir, recursive)
    for warning in inputs.warnings:
        print(warning, flush=True)
    summary_paths = inputs.summaries
    runs_tsv, summary_tsv, summary_json, overview_plot, manifest_path = _checked_plot_paths(g, inputs, plot_format)
    if len(summary_paths) == 0:
        raise ValueError("No benchmark summary TSV files were found under {}.".format(benchmark_dir))
    print("Benchmark summary files discovered: {:,}".format(len(summary_paths)), flush=True)
    run_tables = list()
    skipped_summary_paths = list()
    for summary_path in summary_paths:
        try:
            run_tables.append(_read_benchmark_runs(summary_path))
        except ValueError as exc:
            detail = exc if isinstance(exc, tsv.NulByteError) else f"{summary_path}: {exc}"
            print(f"Skipping unreadable benchmark summary {detail}", flush=True)
            skipped_summary_paths.append(os.path.abspath(summary_path))
    if len(run_tables) == 0:
        raise ValueError("No readable benchmark summary TSV files were found under {}.".format(benchmark_dir))
    runs = pd.concat(run_tables, axis=0, ignore_index=True, sort=False)
    runs["status"] = runs["status"].fillna("unknown").astype(str).str.strip().str.lower()
    parameter_columns = _get_parameter_columns(runs)
    if len(parameter_columns) == 0:
        raise ValueError("No benchmark parameter columns were found in the discovered summaries.")
    metric_columns = _get_metric_columns(runs, requested_metrics=requested_metrics)
    parameter_summary = _build_parameter_summary(
        runs=runs,
        parameter_columns=parameter_columns,
        metric_columns=metric_columns,
    )
    runtime.ensure_output_layout(g, create_dir=True)
    payload = {
        "benchmark_dir": benchmark_dir,
        "recursive": bool(recursive),
        "plot_format": plot_format,
        "metrics": list(metric_columns),
        "counts": {
            "summary_files": int(len(run_tables)),
            "summary_files_skipped": int(len(skipped_summary_paths)),
            "runs": int(runs.shape[0]),
            "pass": int((runs.loc[:, "status"] == "pass").sum()),
            "fail": int((runs.loc[:, "status"] != "pass").sum()),
        },
        "skipped_summary_files": list(skipped_summary_paths),
        "parameter_columns": list(parameter_columns),
        "runs": table.dataframe_records_for_json(runs),
        "parameter_summary": table.dataframe_records_for_json(parameter_summary),
    }
    with ExitStack() as publication:
        for frame, path in ((runs, runs_tsv), (parameter_summary, summary_tsv)):
            with _stage_report(publication, path, "w", encoding="utf-8", newline="") as handle:
                tsv.write_dataframe(frame, handle)
        with _stage_report(publication, summary_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True, allow_nan=False)
        with _stage_report(publication, overview_plot, "wb") as handle:
            _plot_parameter_overview(
                runs=runs,
                parameter_summary=parameter_summary,
                parameter_columns=parameter_columns,
                metric_columns=metric_columns,
                out_file=handle,
                plot_format=plot_format,
            )
        # Recheck final names, including aliases created while rendering.
        _checked_plot_paths(g, inputs, plot_format)
    print("Writing benchmark-plot runs TSV: {}".format(runs_tsv), flush=True)
    print("Writing benchmark-plot summary TSV: {}".format(summary_tsv), flush=True)
    print("Writing benchmark-plot summary JSON: {}".format(summary_json), flush=True)
    print("Writing benchmark-plot overview figure: {}".format(overview_plot), flush=True)
    if manifest_path is not None:
        _write_output_manifest(
            g=g,
            runs_tsv=runs_tsv,
            summary_tsv=summary_tsv,
            summary_json=summary_json,
            overview_plot=overview_plot,
            manifest_path=manifest_path,
        )
    print(
        "Benchmark-plot summary: {} runs, {} pass, {} fail".format(
            int(runs.shape[0]),
            int((runs.loc[:, "status"] == "pass").sum()),
            int((runs.loc[:, "status"] != "pass").sum()),
        ),
        flush=True,
    )
