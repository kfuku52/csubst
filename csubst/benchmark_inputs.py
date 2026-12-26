"""Benchmark-plot discovery shared by CLI preflight and the plot reader."""

import csv
import os
import stat
from typing import NamedTuple


PLOT_FORMATS = ("pdf", "png", "svg")


class BenchmarkInputs(NamedTuple):
    summaries: list[str]
    manifests: list[str]
    warnings: list[str]

    def protected_paths(self):
        for path in self.summaries:
            yield "input benchmark summary", path
        for path in self.manifests:
            yield "input benchmark manifest", path


def benchmark_root(value):
    return os.path.abspath(str(value).strip() or ".")


def _manifest_summaries(path):
    """Prefer a copied summary beside its manifest over the original path."""
    summaries = []
    is_source = False
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t", strict=True)
        header = next((fields for fields in rows if fields), ())
        if "output_kind" not in header:
            return False, []
        for fields in rows:
            row = dict(zip(header, fields))
            if row.get("output_kind") != "benchmark_summary_tsv":
                continue
            is_source = True
            filename = row.get("output_file", "").strip()
            original = row.get("output_path", "").strip()
            if filename:
                local = os.path.join(os.path.dirname(path), filename)
                if os.path.isfile(local) or not original:
                    summaries.append(local)
                    continue
            if original:
                summaries.append(original)
    return is_source, summaries


def discover(root_dir, recursive):
    """Scan once, deferring diagnostics until the plot command has a log."""
    manifests = []
    referenced = []
    summaries = []
    warnings = []
    for directory, dirnames, filenames in os.walk(benchmark_root(root_dir)):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(directory, name)
            if name.endswith("_benchmark_summary.tsv"):
                summaries.append(path)
            elif name.endswith("_outputs.tsv") and os.path.isfile(path):
                try:
                    is_source, paths = _manifest_summaries(path)
                except (OSError, UnicodeError, csv.Error) as exc:
                    warnings.append(f"Skipping unreadable manifest {path}: {exc}")
                    continue
                if is_source:
                    manifests.append(path)
                    referenced.extend(paths)
        if not recursive:
            break

    # Keep the first manifest spelling even when an alias was scanned earlier.
    found = []
    seen_files = set()
    for path in dict.fromkeys(os.path.abspath(p) for p in referenced + summaries):
        try:
            info = os.stat(path)
        except (OSError, ValueError):
            info = None
        if info is None or not stat.S_ISREG(info.st_mode):
            warnings.append(f"Skipping missing benchmark summary: {path}")
            continue
        identity = (info.st_dev, info.st_ino)
        if identity not in seen_files:
            seen_files.add(identity)
            found.append(path)
    return BenchmarkInputs(found, manifests, warnings)


def plot_output_suffixes(plot_format, output_manifest):
    # If parsing failed on the format, keep diagnostics off all prior figures.
    formats = (plot_format,) if plot_format in PLOT_FORMATS else PLOT_FORMATS
    suffixes = [
        "benchmark_plot_runs.tsv", "benchmark_plot_summary.tsv", "benchmark_plot_summary.json",
    ]
    suffixes.extend(f"benchmark_plot_overview.{fmt}" for fmt in formats)
    if output_manifest:
        suffixes.append("outputs.tsv")
    return suffixes
