import csv
import gzip
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from csubst import benchmark_inputs
from csubst import main_benchmark_plot
from csubst import runtime


@pytest.fixture
def stub_benchmark_renderer(monkeypatch):
    def _write_placeholder(**kwargs):
        kwargs["out_file"].write(b"benchmark-plot-placeholder\n")

    monkeypatch.setattr(
        main_benchmark_plot,
        "_plot_parameter_overview",
        _write_placeholder,
    )


def _write_benchmark_summary(dir_path, rows):
    dir_path.mkdir(parents=True, exist_ok=True)
    summary_path = dir_path / "csubst_benchmark_summary.tsv"
    pd.DataFrame(rows).to_csv(summary_path, sep="\t", index=False)
    return summary_path


def _write_benchmark_manifest(dir_path, summary_path):
    manifest_path = dir_path / "csubst_outputs.tsv"
    pd.DataFrame(
        [
            {
                "output_kind": "benchmark_summary_tsv",
                "output_file": os.path.relpath(summary_path, start=dir_path),
                "output_path": str(summary_path),
                "file_exists": "Y",
            }
        ]
    ).to_csv(manifest_path, sep="\t", index=False)
    return manifest_path


@pytest.fixture
def plot_input(tmp_path):
    return _write_benchmark_summary(tmp_path, [{
        "label": "run", "expectation_method": "codon_model", "asrv": "each",
        "nonsyn_recode": "no", "sa_asr_mode": "direct", "pseudocount_mode": "none",
        "elapsed_sec": 1.0,
    }])


@contextmanager
def _check_caller_figure():
    import matplotlib.pyplot as plt

    caller = plt.figure()
    numbers = plt.get_fignums()
    try:
        yield
        assert plt.get_fignums() == numbers
        assert plt.gcf() is caller
    finally:
        plt.close(caller)


@pytest.mark.parametrize("failure, error", [
    ("runs", OSError), ("summary", OSError), ("json", OSError),
    ("figure", OSError), ("figure", KeyboardInterrupt),
])
def test_plot_preparation_failure_preserves_reports(tmp_path, plot_input, monkeypatch, failure, error):
    from matplotlib.figure import Figure

    outdir = tmp_path / "plot"
    outdir.mkdir()
    for suffix in ("runs.tsv", "summary.tsv", "summary.json", "overview.pdf"):
        (outdir / f"csubst_benchmark_plot_{suffix}").write_bytes(b"previous report")
    (outdir / "csubst_outputs.tsv").write_bytes(b"previous manifest")
    (outdir / ".csubst-unrelated.tmp").write_bytes(b"unrelated")
    before = {p: p.read_bytes() for p in outdir.iterdir()}

    if failure == "figure":
        def fail_savefig(self, target, **kwargs):
            if hasattr(target, "write"):
                target.write(b"%PDF-partial")
            else:
                Path(target).write_bytes(b"%PDF-partial")
            raise error("injected failure")

        monkeypatch.setattr(Figure, "savefig", fail_savefig)
    elif failure == "json":
        def fail_dump(payload, handle, **kwargs):
            handle.write("{")
            raise error("injected failure")

        monkeypatch.setattr(json, "dump", fail_dump)
    else:
        write = main_benchmark_plot.tsv.write_dataframe

        def fail_table(frame, target):
            if ("parameter" in frame) == (failure == "summary"):
                write(frame.iloc[:0], target)
                raise error("injected failure")
            write(frame, target)

        monkeypatch.setattr(main_benchmark_plot.tsv, "write_dataframe", fail_table)

    with _check_caller_figure(), pytest.raises(error, match="injected failure"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    assert {p: p.read_bytes() for p in outdir.iterdir()} == before


def test_direct_plot_rechecks_aliases_after_rendering(tmp_path, plot_input, monkeypatch):
    outdir = tmp_path / "plot"
    alias = outdir / "csubst_benchmark_plot_runs.tsv"

    def link_input(**kwargs):
        alias.hardlink_to(plot_input)

    monkeypatch.setattr(main_benchmark_plot, "_plot_parameter_overview", link_input)
    with pytest.raises(ValueError, match="must not overwrite"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    assert list(outdir.iterdir()) == [alias]
    assert alias.samefile(plot_input)


@pytest.mark.parametrize("during_render", [False, True])
@pytest.mark.parametrize("suffix, kind", [
    ("benchmark_plot_runs.tsv", "directory"),
    ("benchmark_plot_summary.tsv", "fifo"),
    ("benchmark_plot_summary.json", "symlink"),
    ("benchmark_plot_overview.pdf", "dangling"),
    ("benchmark_plot_overview.pdf", "loop"),
    ("outputs.tsv", "symlink"),
])
def test_plot_rejects_nonregular_destinations(tmp_path, plot_input, monkeypatch, suffix, kind, during_render):
    outdir = tmp_path / "plot"
    outdir.mkdir()
    destination = outdir / f"csubst_{suffix}"
    target = outdir / "unrelated"
    reports = ("runs.tsv", "summary.tsv", "summary.json", "overview.pdf")
    prior = {outdir / f"csubst_benchmark_plot_{s}" for s in reports}
    prior.update({outdir / "csubst_outputs.tsv", target})
    prior.remove(destination)
    for path in prior:
        path.write_bytes(b"previous")

    entry = tmp_path / "entry"
    if kind == "directory":
        entry.mkdir()
    elif kind == "fifo":
        os.mkfifo(entry)
    elif kind == "loop":
        entry.symlink_to(destination)
    else:
        entry.symlink_to(target if kind == "symlink" else outdir / "missing")
    original = entry.lstat()
    if during_render:
        monkeypatch.setattr(main_benchmark_plot, "_plot_parameter_overview", lambda **kw: entry.rename(destination))
    else:
        entry.rename(destination)
        monkeypatch.setattr(runtime, "atomic_output_file", lambda *a, **kw: pytest.fail("started staging"))

    with _check_caller_figure(), pytest.raises(ValueError, match="regular file") as error:
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    assert str(destination) in str(error.value)
    assert set(outdir.iterdir()) == prior | {destination}
    assert os.path.samestat(destination.lstat(), original)
    assert all(path.read_bytes() == b"previous" for path in prior)


def test_plot_ignores_disabled_nonregular_destinations(tmp_path, plot_input, stub_benchmark_renderer):
    manifest = tmp_path / "csubst_outputs.tsv"
    manifest.mkdir()
    unused = tmp_path / "csubst_benchmark_plot_overview.svg"
    unused.symlink_to(tmp_path / "missing")
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(tmp_path), "benchmark_plot_metrics": "elapsed_sec",
        "output_manifest": False,
    })
    assert manifest.is_dir() and unused.is_symlink()
    assert (tmp_path / "csubst_benchmark_plot_overview.pdf").is_file()


@pytest.mark.parametrize("fmt", ["pdf", "png", "svg"])
def test_plot_renders_literal_text_and_records_final_sizes(tmp_path, plot_input, fmt, monkeypatch):
    import matplotlib
    from csubst import cli

    value, metric = r"$\NotARealCommand$", r"$\NotARealMetric$"
    frame = pd.read_csv(plot_input, sep="\t").rename(columns={"elapsed_sec": metric})
    frame["asrv"] = value
    frame.to_csv(plot_input, sep="\t", index=False)
    monkeypatch.chdir(tmp_path)
    outdir = tmp_path / "plot"
    with _check_caller_figure(), matplotlib.rc_context({"svg.fonttype": "none", "text.parse_math": True}):
        cli.main(["benchmark-plot", "--outdir", "plot", "--benchmark_plot_format", fmt,
                  "--benchmark_plot_metrics", metric])
        assert matplotlib.rcParams["text.parse_math"]

    overview = (outdir / f"csubst_benchmark_plot_overview.{fmt}").read_bytes()
    if fmt == "svg":
        assert b"<svg" in overview and value.encode() in overview and metric.encode() in overview
    else:
        assert overview.startswith(b"%PDF-" if fmt == "pdf" else b"\x89PNG\r\n\x1a\n")
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text())
    assert payload["runs"][0]["asrv"] == value
    assert payload["metrics"] == [metric]
    manifest = pd.read_csv(outdir / "csubst_outputs.tsv", sep="\t")
    assert set(manifest["output_file"]) == {p.name for p in outdir.iterdir()}
    for row in manifest.itertuples():
        assert Path(row.output_path) == outdir / row.output_file
        assert row.file_size_bytes == Path(row.output_path).stat().st_size > 0


def test_plot_permissions(tmp_path, plot_input, stub_benchmark_renderer):
    outdir = tmp_path / "plot"
    outdir.mkdir()
    runs = outdir / "csubst_benchmark_plot_runs.tsv"
    overview = outdir / "csubst_benchmark_plot_overview.pdf"
    runs.touch()
    runs.chmod(0o600)
    overview.touch()
    overview.chmod(0o664)
    old_umask = os.umask(0o027)
    try:
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    finally:
        os.umask(old_umask)
    assert runs.stat().st_mode & 0o777 == 0o600
    assert overview.stat().st_mode & 0o777 == 0o664
    for suffix in ("summary.tsv", "summary.json"):
        assert (outdir / f"csubst_benchmark_plot_{suffix}").stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("destination", ["runs", "figure", "manifest", "log", "broken_manifest", "prior_row"])
def test_direct_plot_checks_destinations_before_writing(
    tmp_path, plot_input, destination, stub_benchmark_renderer,
):
    runs = tmp_path / "csubst_benchmark_plot_runs.tsv"
    figure = tmp_path / "csubst_benchmark_plot_overview.png"
    log = tmp_path / "csubst.log"
    if destination == "manifest":
        _write_benchmark_manifest(tmp_path, plot_input)
    elif destination == "broken_manifest":
        (tmp_path / "csubst_outputs.tsv").write_bytes(b"output_kind\toutput_file\n\xff")
    elif destination == "prior_row":
        custom = tmp_path / "custom.tsv"
        custom.write_bytes(b"prior summary\n")
        (tmp_path / "bad_outputs.tsv").write_bytes(
            b'output_kind\toutput_file\nbenchmark_summary_tsv\tcustom.tsv\n"unfinished'
        )
        figure.hardlink_to(custom)
    elif destination == "runs":
        runs.hardlink_to(plot_input)
    elif destination == "figure":
        figure.symlink_to(plot_input)
    else:
        log.write_bytes(b"prior log\n")
        figure.hardlink_to(log)
        # An earlier non-regular destination must not mask the log collision.
        (tmp_path / "csubst_benchmark_plot_summary.json").symlink_to(runs)
    if not runs.exists():
        runs.write_bytes(b"prior runs\n")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="must not overwrite"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(tmp_path),
            "benchmark_plot_format": "png", "benchmark_plot_metrics": "elapsed_sec",
        })
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_plot_reruns_scan_once_and_respect_disabled_options(
    tmp_path, plot_input, monkeypatch, stub_benchmark_renderer,
):
    from csubst import cli

    monkeypatch.chdir(tmp_path)
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / plot_input.name).write_bytes(plot_input.read_bytes())
    walk = os.walk
    scans = []

    def count_walk(root, *args, **kwargs):
        if Path(root).resolve() == tmp_path.resolve():
            scans.append(root)
        return walk(root, *args, **kwargs)

    monkeypatch.setattr(os, "walk", count_walk)
    args = ["benchmark-plot", "--outdir", ".", "--benchmark_plot_recursive", "no",
            "--benchmark_plot_metrics", "elapsed_sec"]
    for _ in range(2):
        cli.main(args)
        assert (tmp_path / "csubst_outputs.tsv").is_file()
        assert len(pd.read_csv(tmp_path / "csubst_benchmark_plot_runs.tsv", sep="\t")) == 1
    assert len(scans) == 2
    source = _write_benchmark_manifest(tmp_path, plot_input)
    original = source.read_bytes()
    cli.main([*args, "--output_manifest", "no"])
    assert source.read_bytes() == original


def test_collect_copied_benchmark_prefers_local_summary(tmp_path):
    original = _write_benchmark_summary(tmp_path / "original", [{"label": "old"}])
    copied = _write_benchmark_summary(tmp_path / "copy", [{"label": "new"}])
    manifest = _write_benchmark_manifest(copied.parent, copied)
    rows = pd.read_csv(manifest, sep="\t")
    rows["output_path"] = str(original)
    rows.to_csv(manifest, sep="\t", index=False)
    assert main_benchmark_plot._collect_benchmark_summary_paths(copied.parent, False) == [str(copied)]


@pytest.mark.parametrize("damage", [
    pytest.param(b'"unfinished', id="quote"),
    pytest.param(b"\xff", id="utf8"),
    pytest.param(b"\0", id="nul"),
    pytest.param(b"x" * (csv.field_size_limit() + 1), id="field-limit"),
])
def test_damaged_manifest_protects_prior_rows_without_scoring_them(tmp_path, plot_input, damage):
    custom = tmp_path / "custom.tsv"
    good = tmp_path / "good.tsv"
    alias = tmp_path / "alias.tsv"
    custom.touch()
    good.touch()
    alias.hardlink_to(plot_input)
    valid = _write_benchmark_manifest(tmp_path, good)
    bad = tmp_path / "a_outputs.tsv"
    bad.write_bytes(
        b"\xef\xbb\xbfoutput_kind\toutput_file\tnote\r\n"
        b'benchmark_summary_tsv\tcustom.tsv\t"two\nlines"\r\n'
        b"benchmark_summary_tsv\talias.tsv\told\n"
        b"benchmark_summary_tsv\tgood.tsv\tshared\n"
        b"benchmark_summary_tsv\tmissing.tsv\tabsent\n"
        b"benchmark_summary_tsv\tdamaged.tsv\t" + damage +
        b"\nbenchmark_summary_tsv\tlater.tsv\tnext\n"
    )
    (tmp_path / "damaged.tsv").touch()
    (tmp_path / "later.tsv").touch()

    limit = csv.field_size_limit()
    inputs = benchmark_inputs.discover(tmp_path, recursive=True)
    assert csv.field_size_limit() == limit
    assert inputs.summaries == [str(good), str(plot_input)]
    assert {path for _, path in inputs.protected_paths()} == {
        str(valid), str(bad), str(custom), str(good), str(plot_input),
    }
    assert len(inputs.warnings) == 1
    assert f"Skipping unreadable manifest {bad}" in inputs.warnings[0]


def test_discovery_never_opens_nonregular_manifests(tmp_path, monkeypatch, plot_input):
    fifo = tmp_path / "pipe_outputs.tsv"
    os.mkfifo(fifo)
    (tmp_path / "alias_outputs.tsv").symlink_to(fifo)
    original_open = open

    def guard_open(path, *args, **kwargs):
        if os.path.samefile(path, fifo):
            pytest.fail("opening a FIFO would block discovery")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guard_open)
    assert main_benchmark_plot._collect_benchmark_summary_paths(tmp_path, True) == [str(plot_input)]


def test_collect_benchmark_summaries_keeps_manifest_alias_and_distinct_copy(tmp_path):
    original = _write_benchmark_summary(tmp_path, [{"label": "run"}])
    (tmp_path / "a_benchmark_summary.tsv").hardlink_to(original)
    copy = tmp_path / "copy_benchmark_summary.tsv"
    copy.write_bytes(original.read_bytes())
    preferred = tmp_path / "nested" / "z_benchmark_summary.tsv"
    preferred.parent.mkdir()
    preferred.symlink_to(original)
    _write_benchmark_manifest(preferred.parent, preferred)

    paths = main_benchmark_plot._collect_benchmark_summary_paths(tmp_path, True)
    assert paths == [str(preferred), str(copy)]


def test_collect_benchmark_summaries_sorts_directories_and_filenames(tmp_path, monkeypatch):
    first = _write_benchmark_summary(tmp_path, [{"label": "first"}])
    second = tmp_path / "z_benchmark_summary.tsv"
    second.touch()
    third = _write_benchmark_summary(tmp_path / "a", [{"label": "third"}])
    fourth = _write_benchmark_summary(tmp_path / "b", [{"label": "fourth"}])
    walk = os.walk

    def reverse_walk(root):
        for directory, dirs, files in walk(root):
            dirs.sort(reverse=True)
            yield directory, dirs, sorted(files, reverse=True)

    monkeypatch.setattr(os, "walk", reverse_walk)
    collect = main_benchmark_plot._collect_benchmark_summary_paths
    assert collect(tmp_path, False) == [str(first), str(second)]
    assert collect(tmp_path, True) == [str(first), str(second), str(third), str(fourth)]


@pytest.mark.slow
def test_main_benchmark_plot_collects_manifest_and_fallback_outputs(tmp_path):
    bench_a = tmp_path / "bench_a"
    bench_b = tmp_path / "nested" / "bench_b"
    summary_a = _write_benchmark_summary(
        bench_a,
        [
            {
                "label": "exp-codon_model.asrv-each.recode-no.pc-none",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": 12.0,
                "hit_rows": 3,
                "score_max": 7.0,
            },
            {
                "label": "exp-urn.asrv-each.recode-no.pc-none",
                "status": "fail",
                "expectation_method": "urn",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": None,
                "hit_rows": 0,
                "score_max": None,
            },
        ],
    )
    _write_benchmark_manifest(bench_a, summary_a)
    _write_benchmark_summary(
        bench_b,
        [
            {
                "label": "exp-codon_model.asrv-file.recode-3di20.pc-empirical.sa-translate",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "file",
                "nonsyn_recode": "3di20",
                "sa_asr_mode": "translate",
                "pseudocount_mode": "empirical",
                "elapsed_sec": 20.0,
                "hit_rows": 5,
                "score_max": 9.0,
            }
        ],
    )
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "elapsed_sec,hit_rows,score_max",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": True,
        }
    )

    main_benchmark_plot.main_benchmark_plot(g)

    runs_tsv = tmp_path / "plot" / "csubst_benchmark_plot_runs.tsv"
    summary_tsv = tmp_path / "plot" / "csubst_benchmark_plot_summary.tsv"
    summary_json = tmp_path / "plot" / "csubst_benchmark_plot_summary.json"
    overview_png = tmp_path / "plot" / "csubst_benchmark_plot_overview.png"
    manifest_tsv = tmp_path / "plot" / "csubst_outputs.tsv"
    assert runs_tsv.exists() is True
    assert summary_tsv.exists() is True
    assert summary_json.exists() is True
    assert overview_png.exists() is True
    assert overview_png.stat().st_size > 0
    assert manifest_tsv.exists() is True

    runs = pd.read_csv(runs_tsv, sep="\t")
    summary = pd.read_csv(summary_tsv, sep="\t")
    manifest = pd.read_csv(manifest_tsv, sep="\t")
    with open(summary_json, encoding="utf-8") as handle:
        payload = json.load(handle)

    assert runs.shape[0] == 3
    assert set(runs.loc[:, "benchmark_source_name"]) == {"bench_a", "bench_b"}
    codon_model = summary.loc[
        (summary.loc[:, "parameter"] == "expectation_method")
        & (summary.loc[:, "value"] == "codon_model"),
        :
    ].iloc[0]
    urn = summary.loc[
        (summary.loc[:, "parameter"] == "expectation_method")
        & (summary.loc[:, "value"] == "urn"),
        :
    ].iloc[0]
    assert codon_model["total_runs"] == 2
    assert codon_model["pass_runs"] == 2
    assert codon_model["elapsed_sec_mean"] == 16.0
    assert urn["pass_runs"] == 0
    assert urn["fail_runs"] == 1
    assert urn["elapsed_sec_n"] == 0
    assert payload["counts"] == {
        "summary_files": 2,
        "summary_files_skipped": 0,
        "runs": 3,
        "pass": 2,
        "fail": 1,
    }
    assert payload["plot_format"] == "png"
    assert "elapsed_sec" in payload["metrics"]
    assert (manifest.loc[:, "output_kind"] == "benchmark_plot_runs_tsv").any()
    assert (manifest.loc[:, "output_kind"] == "benchmark_plot_summary_tsv").any()
    assert (manifest.loc[:, "output_kind"] == "benchmark_plot_summary_json").any()
    assert (manifest.loc[:, "output_kind"] == "benchmark_plot_overview").any()
    assert (manifest.loc[:, "output_kind"] == "output_manifest").any()


def test_benchmark_plot_writes_strict_json_and_keeps_raw_metrics(tmp_path, stub_benchmark_renderer):
    parameters = {
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
        "status": "pass",
    }
    elapsed = ["inf", "-inf", "", "1.5"]
    _write_benchmark_summary(tmp_path / "bench", [
        {**parameters, "label": f"run{i}", "elapsed_sec": value}
        for i, value in enumerate(elapsed)
    ])
    outdir = tmp_path / "plot"
    g = runtime.ensure_run_context({
        "benchmark_dir": str(tmp_path),
        "benchmark_plot_metrics": "elapsed_sec",
        "outdir": str(outdir),
        "output_prefix": "csubst",
    })

    main_benchmark_plot.main_benchmark_plot(g)

    with (outdir / "csubst_benchmark_plot_summary.json").open(encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=pytest.fail)
    assert [row["elapsed_sec"] for row in payload["runs"]] == [None, None, None, 1.5]
    assert {(row["elapsed_sec_n"], row["elapsed_sec_mean"]) for row in payload["parameter_summary"]} == {(1, 1.5)}
    runs = pd.read_csv(outdir / "csubst_benchmark_plot_runs.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert runs["elapsed_sec"].tolist() == elapsed


def test_benchmark_plot_preserves_literal_labels_and_metric_types(tmp_path, stub_benchmark_renderer):
    labels = ["001", "NA", "true", '  quoted\t"run"\nnext line  ']
    # Separate files exercise type inference even for numeric and boolean labels.
    for i, label in enumerate(labels):
        _write_benchmark_summary(tmp_path / str(i), [{
            "label": label, "expectation_method": "codon_model", "asrv": "each",
            "nonsyn_recode": "no", "sa_asr_mode": "direct", "pseudocount_mode": "none",
            "elapsed_sec": 1.25, "hit_rows": 3, "status": " PASS ",
        }])
    outdir = tmp_path / "plot"
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec,hit_rows",
    })

    runs = pd.read_csv(outdir / "csubst_benchmark_plot_runs.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert runs["label"].tolist() == labels
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert [row["label"] for row in payload["runs"]] == labels
    for row in payload["runs"]:
        assert row["status"] == "pass"
        assert row["elapsed_sec"] == 1.25
        assert row["hit_rows"] == 3 and isinstance(row["hit_rows"], int)


@pytest.mark.parametrize("label", ["", "  "])
def test_benchmark_plot_rejects_blank_label(plot_input, label):
    rows = pd.read_csv(plot_input, sep="\t")
    rows["label"] = label
    rows.to_csv(plot_input, sep="\t", index=False)
    with pytest.raises(ValueError, match="blank required fields"):
        main_benchmark_plot._read_benchmark_runs(plot_input)


def test_benchmark_plot_allows_missing_optional_fields(tmp_path, stub_benchmark_renderer):
    summary = tmp_path / "short_benchmark_summary.tsv"
    summary.write_text(
        "label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\telapsed_sec\tstatus\n"
        "short\turn\teach\tno\tdirect\tnone\n"
        "blank\turn\teach\tno\tdirect\tnone\t2.5\t\n",
        encoding="utf-8",
    )
    outdir = tmp_path / "plot"
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
    })
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert [(row["label"], row["elapsed_sec"], row["status"]) for row in payload["runs"]] == [
        ("short", None, "unknown"), ("blank", 2.5, "unknown"),
    ]
    assert payload["counts"]["fail"] == 2


def test_benchmark_plot_preserves_compressed_summary_fields(tmp_path):
    path = tmp_path / "summary.tsv.gz"
    path.write_bytes(gzip.compress(
        b"label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\telapsed_sec\tnote\n"
        b'"#run\\0\npart two"\turn\teach\tno\tdirect\tnone\t1.25\t#literal\\0\n'
        b"001\turn\teach\tno\tdirect\tnone\tNA\n"
    ))
    runs = main_benchmark_plot._read_benchmark_runs(path)
    assert runs["label"].tolist() == ["#run\\0\npart two", "001"]
    assert runs["note"].iloc[0] == "#literal\\0"
    assert runs["status"].tolist() == ["pass", "pass"]
    assert pd.api.types.is_float_dtype(runs["elapsed_sec"])
    assert runs["elapsed_sec"].iloc[0] == 1.25
    assert runs.loc[1, ["elapsed_sec", "note"]].isna().all()


def test_benchmark_plot_skips_entire_summaries_with_nul(tmp_path, plot_input, capsys, stub_benchmark_renderer):
    header = "label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\tstatus\telapsed_sec\tnote\n"
    row = "bad\turn\teach\tno\tdirect\tnone\tpass\t1.25\tok\n"
    status = tmp_path / "status_benchmark_summary.tsv"
    status.write_text(header + row.replace("pass", "pass\x00failed"), encoding="utf-8")
    metric = tmp_path / "metrics.tsv.gz"
    metric.write_bytes(gzip.compress((header + row.replace("1.25", "1.25\x0099")).encode()))
    _write_benchmark_manifest(tmp_path, metric)
    # Put the bad field beyond the header probe and the first pandas read.
    late = tmp_path / "late_benchmark_summary.tsv"
    late.write_text(header + row * 10_000 + row.replace("ok", '"ok\n\x00hidden"'), encoding="utf-8")

    outdir = tmp_path / "plot"
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
    })
    lines = capsys.readouterr().out.splitlines()
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert set(payload["skipped_summary_files"]) == {str(status), str(metric), str(late)}
    for path in payload["skipped_summary_files"]:
        assert any(f"Skipping unreadable benchmark summary {path}" in line and "NUL" in line for line in lines)
    assert payload["counts"] == {
        "summary_files": 1, "summary_files_skipped": 3, "runs": 1, "pass": 1, "fail": 0,
    }
    assert [row["benchmark_summary_tsv"] for row in payload["runs"]] == [str(plot_input)]


def test_benchmark_plot_rejects_nul_header_when_no_other_summary(tmp_path, plot_input, capsys):
    plot_input.write_bytes(plot_input.read_bytes().replace(b"label", b"label\x00suffix"))
    outdir = tmp_path / "plot"
    with pytest.raises(ValueError, match="No readable benchmark summary TSV files were found"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    assert any(str(plot_input) in line and "NUL" in line for line in capsys.readouterr().out.splitlines())
    assert not outdir.exists()


@pytest.fixture
def duplicate_header_summaries(tmp_path):
    header = "label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\tstatus\telapsed_sec"
    row = "bad\turn\teach\tno\tdirect\tnone\tpass\t1.25"
    duplicates = [("status", "fail"), ("elapsed_sec", "9"), ("asrv", "pool"), ("label", "other")]
    paths = {}
    for i, (name, value) in enumerate(duplicates):
        path = tmp_path / f"{i}_benchmark_summary.tsv"
        path.write_text(f'{header}\t"{name}"\n{row}\t{value}\n', encoding="utf-8")
        paths[str(path)] = name
    return paths


def test_benchmark_plot_skips_duplicate_headers(
    tmp_path, plot_input, duplicate_header_summaries, capsys, stub_benchmark_renderer,
):
    outdir = tmp_path / "plot"
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
    })
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert payload["counts"] == {
        "summary_files": 1, "summary_files_skipped": 4, "runs": 1, "pass": 1, "fail": 0,
    }
    assert payload["skipped_summary_files"] == list(duplicate_header_summaries)
    assert [row["benchmark_summary_tsv"] for row in payload["runs"]] == [str(plot_input)]
    lines = capsys.readouterr().out.splitlines()
    for path, name in duplicate_header_summaries.items():
        assert any(
            f"Skipping unreadable benchmark summary {path}" in line and "duplicate header" in line and name in line
            for line in lines
        )


def test_benchmark_plot_fails_when_all_headers_have_duplicates(tmp_path, duplicate_header_summaries):
    outdir = tmp_path / "plot"
    with pytest.raises(ValueError, match="No readable benchmark summary TSV files were found"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    assert not outdir.exists()


def test_benchmark_plot_keeps_distinct_literal_headers(tmp_path):
    path = tmp_path / "literal_benchmark_summary.tsv"
    path.write_text(
        "label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\tstatus\tstatus.1\tNA\tNaN\n"
        "NA\turn\teach\tno\tdirect\tnone\tfail\tpass\t1\t2\n",
        encoding="utf-8",
    )
    runs = main_benchmark_plot._read_benchmark_runs(path)
    assert runs.loc[0, ["label", "status", "status.1", "NA", "NaN"]].tolist() == ["NA", "fail", "pass", 1, 2]


@pytest.fixture
def overwide_summaries(tmp_path):
    header = "label\texpectation_method\tasrv\tnonsyn_recode\tsa_asr_mode\tpseudocount_mode\tstatus\telapsed_sec\n"
    row = "run001\turn\teach\tno\tdirect\tnone\tpass\t1.25"
    paths = []
    for name, records in [
        ("extra", f"{row}\textra\n{row}\n"),
        ("later", f"{row}\n{row}\tmore\n"),
        ("numeric", "".join(row.replace("run001", label) + "\t\n" for label in ("0", "1"))),
        ("trailing", f"{row}\t\n"),
    ]:
        path = tmp_path / f"{name}_benchmark_summary.tsv"
        path.write_text(header + records, encoding="utf-8")
        paths.append(str(path))
    return paths


def test_benchmark_plot_skips_entire_overwide_files(
    tmp_path, plot_input, overwide_summaries, capsys, stub_benchmark_renderer,
):
    outdir = tmp_path / "plot"
    main_benchmark_plot.main_benchmark_plot({
        "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
    })
    output = capsys.readouterr().out
    for path in overwide_summaries:
        assert f"Skipping unreadable benchmark summary {path}" in output
    runs = pd.read_csv(outdir / "csubst_benchmark_plot_runs.tsv", sep="\t")
    assert runs["benchmark_summary_tsv"].tolist() == [str(plot_input)]
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert payload["skipped_summary_files"] == overwide_summaries
    assert payload["counts"] == {
        "summary_files": 1, "summary_files_skipped": 4, "runs": 1, "pass": 1, "fail": 0,
    }
    assert [row["label"] for row in payload["runs"]] == ["run"]


def test_benchmark_plot_reports_when_all_files_are_overwide(tmp_path, overwide_summaries, capsys):
    outdir = tmp_path / "plot"
    with pytest.raises(ValueError, match="No readable benchmark summary TSV files were found"):
        main_benchmark_plot.main_benchmark_plot({
            "benchmark_dir": str(tmp_path), "outdir": str(outdir), "benchmark_plot_metrics": "elapsed_sec",
        })
    output = capsys.readouterr().out
    for path in overwide_summaries:
        assert any(path in line and "fields" in line for line in output.splitlines())
    assert not outdir.exists()


def test_main_benchmark_plot_defaults_status_only_for_legacy_summaries(tmp_path, stub_benchmark_renderer):
    parameters = {
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }
    _write_benchmark_summary(tmp_path / "legacy", [{**parameters, "label": "legacy", "elapsed_sec": 12}])
    _write_benchmark_summary(
        tmp_path / "modern",
        [
            {**parameters, "label": "passed", "status": "pass", "elapsed_sec": 24},
            {**parameters, "label": "blank", "status": "", "elapsed_sec": 48},
            {**parameters, "label": "failed", "status": "fail", "elapsed_sec": 96},
        ],
    )
    outdir = tmp_path / "plot"
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_metrics": "elapsed_sec",
            "outdir": str(outdir),
            "output_prefix": "csubst",
            "output_manifest": False,
        }
    )

    main_benchmark_plot.main_benchmark_plot(g)

    runs = pd.read_csv(outdir / "csubst_benchmark_plot_runs.tsv", sep="\t")
    assert runs.set_index("label")["status"].to_dict() == {
        "legacy": "pass",
        "passed": "pass",
        "blank": "unknown",
        "failed": "fail",
    }
    payload = json.loads((outdir / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert payload["counts"] == {
        "summary_files": 2,
        "summary_files_skipped": 0,
        "runs": 4,
        "pass": 2,
        "fail": 2,
    }
    summary = pd.read_csv(outdir / "csubst_benchmark_plot_summary.tsv", sep="\t")
    codon_model = summary.set_index(["parameter", "value"]).loc[("expectation_method", "codon_model")]
    assert codon_model["total_runs"] == 4
    assert codon_model["pass_runs"] == 2
    assert codon_model["fail_runs"] == 2
    assert codon_model["elapsed_sec_n"] == 2
    assert codon_model["elapsed_sec_mean"] == 18.0


def test_main_benchmark_plot_skips_unreadable_summaries(
    tmp_path,
    capsys,
    stub_benchmark_renderer,
):
    good_dir = tmp_path / "good"
    bad_dir = tmp_path / "bad"
    _write_benchmark_summary(
        good_dir,
        [
            {
                "label": "exp-codon_model.asrv-each.recode-no.pc-none",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": 12.0,
                "hit_rows": 3,
                "score_max": 7.0,
            }
        ],
    )
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "csubst_benchmark_summary.tsv").write_text("not a tsv\n", encoding="utf-8")
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "elapsed_sec,hit_rows,score_max",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": True,
        }
    )

    main_benchmark_plot.main_benchmark_plot(g)

    captured = capsys.readouterr()
    assert "Skipping unreadable benchmark summary" in captured.out
    runs = pd.read_csv(tmp_path / "plot" / "csubst_benchmark_plot_runs.tsv", sep="\t")
    payload = json.loads((tmp_path / "plot" / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert runs.shape[0] == 1
    assert payload["counts"] == {
        "summary_files": 1,
        "summary_files_skipped": 1,
        "runs": 1,
        "pass": 1,
        "fail": 0,
    }
    assert payload["skipped_summary_files"] == [str((bad_dir / "csubst_benchmark_summary.tsv").resolve())]


def test_main_benchmark_plot_raises_when_all_summaries_are_unreadable(tmp_path):
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "csubst_benchmark_summary.tsv").write_text("not a tsv\n", encoding="utf-8")
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "elapsed_sec,hit_rows,score_max",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": True,
        }
    )

    with pytest.raises(ValueError, match="No readable benchmark summary TSV files were found"):
        main_benchmark_plot.main_benchmark_plot(g)


def test_main_benchmark_plot_rejects_unknown_metrics(tmp_path):
    good_dir = tmp_path / "good"
    _write_benchmark_summary(
        good_dir,
        [
            {
                "label": "exp-codon_model.asrv-each.recode-no.pc-none",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": 12.0,
                "hit_rows": 3,
                "score_max": 7.0,
            }
        ],
    )
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "not_a_metric,also_bad",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": False,
        }
    )

    with pytest.raises(ValueError, match="Invalid --benchmark_plot_metrics"):
        main_benchmark_plot.main_benchmark_plot(g)


def test_main_benchmark_plot_skips_structurally_invalid_summaries(
    tmp_path,
    capsys,
    stub_benchmark_renderer,
):
    good_dir = tmp_path / "good"
    invalid_dir = tmp_path / "invalid"
    _write_benchmark_summary(
        good_dir,
        [
            {
                "label": "exp-codon_model.asrv-each.recode-no.pc-none",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": 12.0,
                "hit_rows": 3,
                "score_max": 7.0,
            }
        ],
    )
    invalid_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"foo": "bar", "baz": 1}]).to_csv(
        invalid_dir / "csubst_benchmark_summary.tsv",
        sep="\t",
        index=False,
    )
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "elapsed_sec,hit_rows,score_max",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": False,
        }
    )

    main_benchmark_plot.main_benchmark_plot(g)

    captured = capsys.readouterr()
    assert "Skipping unreadable benchmark summary" in captured.out
    runs = pd.read_csv(tmp_path / "plot" / "csubst_benchmark_plot_runs.tsv", sep="\t")
    payload = json.loads((tmp_path / "plot" / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert runs.shape[0] == 1
    assert set(runs.loc[:, "benchmark_source_name"]) == {"good"}
    assert payload["counts"] == {
        "summary_files": 1,
        "summary_files_skipped": 1,
        "runs": 1,
        "pass": 1,
        "fail": 0,
    }
    assert payload["skipped_summary_files"] == [str((invalid_dir / "csubst_benchmark_summary.tsv").resolve())]


@pytest.mark.filterwarnings("error:'str' is not supported as a fill value")
def test_main_benchmark_plot_skips_summaries_with_blank_required_fields(
    tmp_path,
    capsys,
    stub_benchmark_renderer,
):
    good_dir = tmp_path / "good"
    blank_dir = tmp_path / "blank"
    _write_benchmark_summary(
        good_dir,
        [
            {
                "label": "exp-codon_model.asrv-each.recode-no.pc-none",
                "status": "pass",
                "expectation_method": "codon_model",
                "asrv": "each",
                "nonsyn_recode": "no",
                "sa_asr_mode": "direct",
                "pseudocount_mode": "none",
                "elapsed_sec": 12.0,
                "hit_rows": 3,
                "score_max": 7.0,
            }
        ],
    )
    _write_benchmark_summary(
        blank_dir,
        [
            {
                "label": "",
                "status": "pass",
                "expectation_method": "",
                "asrv": "",
                "nonsyn_recode": "",
                "sa_asr_mode": "",
                "pseudocount_mode": "",
            }
        ],
    )
    g = runtime.ensure_run_context(
        {
            "benchmark_dir": str(tmp_path),
            "benchmark_plot_recursive": True,
            "benchmark_plot_metrics": "elapsed_sec,hit_rows,score_max",
            "benchmark_plot_format": "png",
            "outdir": str(tmp_path / "plot"),
            "output_prefix": "csubst",
            "log_file": "",
            "output_manifest": False,
        }
    )

    main_benchmark_plot.main_benchmark_plot(g)

    captured = capsys.readouterr()
    assert "Skipping unreadable benchmark summary" in captured.out
    runs = pd.read_csv(tmp_path / "plot" / "csubst_benchmark_plot_runs.tsv", sep="\t")
    payload = json.loads((tmp_path / "plot" / "csubst_benchmark_plot_summary.json").read_text(encoding="utf-8"))
    assert runs.shape[0] == 1
    assert set(runs.loc[:, "benchmark_source_name"]) == {"good"}
    assert payload["counts"] == {
        "summary_files": 1,
        "summary_files_skipped": 1,
        "runs": 1,
        "pass": 1,
        "fail": 0,
    }
    assert payload["skipped_summary_files"] == [str((blank_dir / "csubst_benchmark_summary.tsv").resolve())]
