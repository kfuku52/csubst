"""Benchmark-plot discovery shared by CLI preflight and the plot reader."""

import csv
import os
import re
import stat
from itertools import chain
from typing import NamedTuple


PLOT_FORMATS = ("pdf", "png", "svg")


class BenchmarkInputs(NamedTuple):
    summaries: list[str]
    manifests: list[str]
    warnings: list[str]
    protected_only: tuple[str, ...] = ()

    def protected_paths(self):
        for path in chain(self.summaries, self.protected_only):
            yield "input benchmark summary", path
        for path in self.manifests:
            yield "input benchmark manifest", path


def benchmark_root(value):
    return os.path.abspath(str(value).strip() or ".")


def _manifest_lines(handle):
    # surrogateescape defers UTF-8 errors in the read-ahead buffer until
    # csv.reader reaches the affected line, after yielding earlier records.
    for number, line in enumerate(handle, 1):
        if "\x00" in line:
            raise csv.Error(f"NUL byte on line {number}")
        if re.search(r"[\udc80-\udcff]", line):
            raise UnicodeError(f"invalid UTF-8 on line {number}")
        yield line.removeprefix("\ufeff") if number == 1 else line


def _collect_manifest_summaries(path, summaries):
    """Append each complete reference so earlier rows survive a read error."""
    is_source = False
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
        rows = csv.reader(_manifest_lines(handle), delimiter="\t", strict=True)
        header = next((fields for fields in rows if fields), ())
        for fields in rows:
            row = dict(zip(header, fields))
            if row.get("output_kind") != "benchmark_summary_tsv":
                continue
            is_source = True
            filename = row.get("output_file", "").strip()
            original = row.get("output_path", "").strip()
            if filename:
                # Prefer a copied summary beside its manifest over the original.
                local = os.path.join(os.path.dirname(path), filename)
                if os.path.isfile(local) or not original:
                    summaries.append(local)
                    continue
            if original:
                summaries.append(original)
    return is_source


def discover(root_dir, recursive):
    """Scan once, deferring diagnostics until the plot command has a log."""
    manifests = []
    referenced = []
    from_damaged_manifests = []
    summaries = []
    warnings = []
    for directory, dirnames, filenames in os.walk(benchmark_root(root_dir)):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(directory, name)
            if name.endswith("_benchmark_summary.tsv"):
                summaries.append(path)
            elif name.endswith("_outputs.tsv") and os.path.isfile(path):
                paths = []
                try:
                    is_source = _collect_manifest_summaries(path, paths)
                except (OSError, UnicodeError, csv.Error) as exc:
                    warnings.append(f"Skipping unreadable manifest {path}: {exc}")
                    manifests.append(path)
                    from_damaged_manifests.extend(paths)
                    continue
                if is_source:
                    manifests.append(path)
                    referenced.extend(paths)
        if not recursive:
            break

    # Choose aliases from readable manifests and the directory scan first.
    # A damaged manifest must never choose the spelling used for aggregation.
    seen_files = set()
    found = list(_existing_summaries(referenced + summaries, seen_files, warnings))
    protected_only = tuple(_existing_summaries(from_damaged_manifests, seen_files))
    return BenchmarkInputs(found, manifests, warnings, protected_only)


def _existing_summaries(paths, seen_files, warnings=None):
    for path in dict.fromkeys(os.path.abspath(p) for p in paths):
        try:
            info = os.stat(path)
        except (OSError, ValueError):
            info = None
        if info is None or not stat.S_ISREG(info.st_mode):
            if warnings is not None:
                warnings.append(f"Skipping missing benchmark summary: {path}")
            continue
        identity = (info.st_dev, info.st_ino)
        if identity not in seen_files:
            seen_files.add(identity)
            yield path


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
