import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from csubst import main_benchmark
from csubst import output_safety
from csubst import runtime


def _base_benchmark_config(tmp_path, **overrides):
    cfg = {
        "outdir": str(tmp_path / "benchmark"),
        "output_prefix": "csubst",
        "log_file": "",
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
        "pseudocount_alpha": "0.0",
        "pseudocount_target": "both",
        "pseudocount_report": False,
        "calc_omega_pvalue": False,
        "full_cds_alignment_file": "",
        "benchmark_expectation_methods": "",
        "benchmark_asrv_modes": "",
        "benchmark_nonsyn_recode_modes": "",
        "benchmark_sa_asr_modes": "",
        "benchmark_pseudocount_modes": "",
        "benchmark_keep_going": True,
        "benchmark_score_column": "omegaCany2spe",
        "benchmark_ocn_column": "OCNany2spe",
        "benchmark_min_score": 5.0,
        "benchmark_min_ocn": 2.0,
        "cb": True,
    }
    cfg.update(overrides)
    return runtime.ensure_run_context(cfg)


def test_iter_benchmark_configs_expands_default_3di_asr_modes():
    g = runtime.ensure_run_context(
        {
            "expectation_method": "codon_model",
            "asrv": "each",
            "nonsyn_recode": "no",
            "sa_asr_mode": "direct",
            "pseudocount_mode": "none",
            "benchmark_expectation_methods": "",
            "benchmark_asrv_modes": "",
            "benchmark_nonsyn_recode_modes": "no,3di20",
            "benchmark_sa_asr_modes": "",
            "benchmark_pseudocount_modes": "",
        }
    )
    configs = main_benchmark._iter_benchmark_configs(g)
    labels = [cfg["label"] for cfg in configs]
    assert any(["recode-no" in label for label in labels])
    assert any([("recode-3di20" in label) and ("sa-direct" in label) for label in labels])
    assert any([("recode-3di20" in label) and ("sa-translate" in label) for label in labels])


def test_iter_benchmark_configs_rejects_invalid_grid_tokens():
    g = runtime.ensure_run_context(
        {
            "expectation_method": "codon_model",
            "asrv": "each",
            "nonsyn_recode": "no",
            "sa_asr_mode": "direct",
            "pseudocount_mode": "none",
            "benchmark_expectation_methods": "bogus",
            "benchmark_asrv_modes": "",
            "benchmark_nonsyn_recode_modes": "",
            "benchmark_sa_asr_modes": "",
            "benchmark_pseudocount_modes": "",
        }
    )
    with pytest.raises(ValueError, match="Unsupported benchmark expectation method"):
        main_benchmark._iter_benchmark_configs(g)


def test_iter_benchmark_configs_deduplicates_asrv_for_codon_model():
    g = runtime.ensure_run_context(
        {
            "expectation_method": "codon_model",
            "asrv": "no",
            "nonsyn_recode": "no",
            "sa_asr_mode": "direct",
            "pseudocount_mode": "none",
            "benchmark_expectation_methods": "codon_model,urn",
            "benchmark_asrv_modes": "no,each,file",
            "benchmark_nonsyn_recode_modes": "",
            "benchmark_sa_asr_modes": "",
            "benchmark_pseudocount_modes": "",
        }
    )

    configs = main_benchmark._iter_benchmark_configs(g)

    codon_model_configs = [cfg for cfg in configs if cfg["expectation_method"] == "codon_model"]
    urn_configs = [cfg for cfg in configs if cfg["expectation_method"] == "urn"]
    assert len(codon_model_configs) == 1
    assert codon_model_configs[0]["asrv"] == "no"
    assert sorted([cfg["asrv"] for cfg in urn_configs]) == ["each", "file", "no"]


def test_main_benchmark_writes_summary_for_pass_and_fail_runs(tmp_path, monkeypatch):
    g = _base_benchmark_config(
        tmp_path,
        benchmark_expectation_methods="codon_model,urn",
    )

    def _fake_main_analyze(local_g):
        if local_g["expectation_method"] == "urn":
            raise ValueError("synthetic failure")
        df = pd.DataFrame(
            {
                "OCNany2spe": [1.0, 3.0],
                "omegaCany2spe": [4.0, 7.0],
            }
        )
        df.to_csv(runtime.output_path(local_g, "cb_2.tsv"), sep="\t", index=False)

    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_main_analyze)

    with pytest.raises(ValueError, match="Benchmark failed.*synthetic failure"):
        main_benchmark.main_benchmark(g)

    summary_tsv = tmp_path / "benchmark" / "csubst_benchmark_summary.tsv"
    summary_json = tmp_path / "benchmark" / "csubst_benchmark_summary.json"
    manifest_tsv = tmp_path / "benchmark" / "csubst_outputs.tsv"
    assert summary_tsv.exists() is True
    assert summary_json.exists() is True
    assert manifest_tsv.exists() is True
    summary = pd.read_csv(summary_tsv, sep="\t")
    with open(summary_json, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert summary.shape[0] == 2
    assert payload["counts"] == {"pass": 1, "fail": 1}
    assert payload["score_column"] == "omegaCany2spe"
    assert len(payload["rows"]) == 2
    passed = summary.loc[summary["status"] == "pass", :].iloc[0]
    failed = summary.loc[summary["status"] == "fail", :].iloc[0]
    assert passed["hit_rows"] == 1
    assert passed["score_max"] == 7.0
    assert "synthetic failure" in failed["error_message"]
    assert passed["search_log"] != ""
    assert failed["search_log"] != ""
    assert (summary.loc[:, "search_log"] != summary.loc[:, "run_log"]).all()
    assert pd.Series(summary["search_log"]).map(lambda path: os.path.exists(path)).all()
    manifest = pd.read_csv(manifest_tsv, sep="\t")
    assert (manifest["output_kind"] == "benchmark_summary_tsv").any()
    assert (manifest["output_kind"] == "benchmark_summary_json").any()
    assert (manifest["output_kind"] == "benchmark_run_log").any()
    assert (manifest["output_kind"] == "benchmark_search_log").any()
    assert (manifest["output_kind"] == "output_manifest").any()
    assert (manifest.loc[manifest["output_kind"] == "benchmark_search_log", "file_exists"] == "Y").all()


def test_benchmark_writes_strict_json_without_changing_summary_or_tsv(tmp_path):
    summary = pd.DataFrame({
        "status": ["pass"],
        "label": ["inf"],
        "score_max": [float("inf")],
        "score_median": [float("-inf")],
        "elapsed_sec": [float("nan")],
        "error_message": [pd.NA],
        "hit_rows": [3],
        "flag": [True],
    })
    original = summary.copy()
    g = _base_benchmark_config(tmp_path, outdir=str(tmp_path))

    old_umask = os.umask(0o027)
    try:
        summary_tsv, summary_json = main_benchmark._write_benchmark_outputs(g, summary)
    finally:
        os.umask(old_umask)
    for path in (summary_tsv, summary_json):
        assert os.stat(path).st_mode & 0o777 == 0o640

    with open(summary_json, encoding="utf-8") as handle:
        row, = json.load(handle, parse_constant=pytest.fail)["rows"]
    assert row["score_max"] is None and row["score_median"] is None
    assert row["elapsed_sec"] is None and row["error_message"] is None
    assert row["label"] == "inf"
    assert type(row["hit_rows"]) is int and row["hit_rows"] == 3
    assert row["flag"] is True
    pd.testing.assert_frame_equal(summary, original)
    with open(summary_tsv, encoding="utf-8") as handle:
        assert handle.read() == original.to_csv(sep="\t", index=False)


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_benchmark_preserves_reports_on_partial_json(tmp_path, monkeypatch, error):
    g = _base_benchmark_config(tmp_path)
    outdir = tmp_path / "benchmark"
    outdir.mkdir()
    for name in ("csubst_benchmark_summary.tsv", "csubst_benchmark_summary.json", "csubst_outputs.tsv"):
        (outdir / name).write_text("old " + name)
    before = {path: path.read_bytes() for path in outdir.iterdir()}

    def fail_dump(payload, handle, **kwargs):
        handle.write("{")
        raise error("interrupted write")

    monkeypatch.setattr(json, "dump", fail_dump)
    monkeypatch.setattr(main_benchmark, "_run_single_config", lambda **kw: {"status": "fail", "label": "a", "elapsed_sec": 1})
    with pytest.raises(error, match="interrupted write"):
        main_benchmark.main_benchmark(g)
    assert {path: path.read_bytes() for path in outdir.iterdir() if path.name != "runs"} == before


@pytest.mark.parametrize("kind", ["input", "log", "symlink", "manifest"])
def test_benchmark_rechecks_destinations_after_json(tmp_path, monkeypatch, kind):
    g = _base_benchmark_config(tmp_path, outdir=str(tmp_path), log_file=str(tmp_path / "run.log"))
    source = tmp_path / ("run.log" if kind == "log" else "input.tsv")
    source.write_text("protected")
    summary = tmp_path / "csubst_benchmark_summary.tsv"
    summary.write_text("previous")
    target = tmp_path / ("csubst_outputs.tsv" if kind == "manifest" else "csubst_benchmark_summary.json")
    dump = json.dump

    def change_destination(*args, **kwargs):
        dump(*args, **kwargs)
        if kind == "manifest":
            target.mkdir()
        elif kind == "symlink":
            target.symlink_to("missing")
        else:
            target.hardlink_to(source)

    monkeypatch.setattr(json, "dump", change_destination)
    protected = [("input table", source)] if kind == "input" else []
    message = "regular file" if kind in ("symlink", "manifest") else "must not overwrite"
    with output_safety.output_context(protected), pytest.raises(ValueError, match=message):
        main_benchmark._write_benchmark_outputs(g, pd.DataFrame({"status": ["pass"]}))
    assert source.read_text() == "protected" and summary.read_text() == "previous"
    assert set(tmp_path.iterdir()) == {source, summary, target}


def test_prepare_run_context_keeps_shared_cache_paths_at_benchmark_root(tmp_path):
    g = _base_benchmark_config(
        tmp_path,
        nonsyn_recode="3di20",
        full_cds_alignment_file="full.fa",
        alignment_file="aln.fa",
        prostt5_cache_file="shared/prostt5.tsv",
        sa_state_cache_file="shared/sa_cache.npz",
    )
    config = {
        "label": "demo",
        "expectation_method": "urn",
        "asrv": "each",
        "nonsyn_recode": "3di20",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }

    local_a = main_benchmark._prepare_run_context(g, config, str(tmp_path / "benchmark" / "runs" / "001.demo"))
    local_b = main_benchmark._prepare_run_context(g, config, str(tmp_path / "benchmark" / "runs" / "002.demo"))

    expected_prostt5 = str(tmp_path / "benchmark" / "shared" / "prostt5.tsv")
    expected_sa_cache = str(tmp_path / "benchmark" / "shared" / "sa_cache.npz")
    assert local_a["prostt5_cache_file"] == expected_prostt5
    assert local_b["prostt5_cache_file"] == expected_prostt5
    assert local_a["sa_state_cache_file"] == expected_sa_cache
    assert local_b["sa_state_cache_file"] == expected_sa_cache
    assert str(tmp_path / "benchmark" / "runs" / "001.demo") not in local_a["prostt5_cache_file"]
    assert str(tmp_path / "benchmark" / "runs" / "002.demo") not in local_b["sa_state_cache_file"]


def test_prepare_run_context_retargets_inferred_iqtree_paths_for_3di20(tmp_path):
    iqtree_outdir = tmp_path / "iqtree"
    trimmed_prefix = runtime.infer_iqtree_output_prefix(
        alignment_file="trimmed.fa",
        iqtree_outdir=str(iqtree_outdir),
    )
    g = _base_benchmark_config(
        tmp_path,
        alignment_file="trimmed.fa",
        full_cds_alignment_file="full.fa",
        iqtree_outdir=str(iqtree_outdir),
        iqtree_treefile=trimmed_prefix + ".treefile",
        iqtree_state=trimmed_prefix + ".state",
        iqtree_rate=trimmed_prefix + ".rate",
        iqtree_iqtree=trimmed_prefix + ".iqtree",
        iqtree_log=trimmed_prefix + ".log",
        path_iqtree_treefile=trimmed_prefix + ".treefile",
        path_iqtree_state=trimmed_prefix + ".state",
        path_iqtree_rate=trimmed_prefix + ".rate",
        path_iqtree_iqtree=trimmed_prefix + ".iqtree",
        path_iqtree_log=trimmed_prefix + ".log",
    )
    config = {
        "label": "demo",
        "expectation_method": "urn",
        "asrv": "each",
        "nonsyn_recode": "3di20",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }

    local_g = main_benchmark._prepare_run_context(g, config, str(tmp_path / "benchmark" / "runs" / "001.demo"))

    full_prefix = runtime.infer_iqtree_output_prefix(
        alignment_file="full.fa",
        iqtree_outdir=str(iqtree_outdir),
    )
    assert local_g["alignment_file"] == "full.fa"
    assert local_g["iqtree_treefile"] == full_prefix + ".treefile"
    assert local_g["iqtree_state"] == full_prefix + ".state"
    assert local_g["iqtree_rate"] == full_prefix + ".rate"
    assert local_g["path_iqtree_state"] == full_prefix + ".state"
    assert local_g["path_iqtree_rate"] == full_prefix + ".rate"


def test_main_benchmark_rejects_nonfinite_thresholds(tmp_path):
    g = _base_benchmark_config(
        tmp_path,
        benchmark_min_score=float("nan"),
    )
    with pytest.raises(ValueError, match="benchmark_min_score"):
        main_benchmark.main_benchmark(g)


def test_main_benchmark_requires_cb_output(tmp_path):
    g = _base_benchmark_config(
        tmp_path,
        cb=False,
    )
    with pytest.raises(ValueError, match="requires --cb yes"):
        main_benchmark.main_benchmark(g)


def test_run_single_config_refreshes_search_log_on_rerun(tmp_path, monkeypatch):
    g = _base_benchmark_config(tmp_path)
    config = {
        "label": "demo",
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }
    run_dir = str(tmp_path / "benchmark" / "runs" / "001.demo")

    def _fake_first(local_g):
        print("RUN1")

    def _fake_second(local_g):
        print("RUN2")

    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_first)
    main_benchmark._run_single_config(g, config, run_dir)
    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_second)
    second = main_benchmark._run_single_config(g, config, run_dir)

    search_log_text = Path(second["search_log"]).read_text(encoding="utf-8")
    benchmark_log_text = Path(second["run_log"]).read_text(encoding="utf-8")
    assert "RUN1" not in search_log_text
    assert "RUN2" in search_log_text
    assert search_log_text == benchmark_log_text


def test_run_single_config_clears_stale_cb_summary_on_failure(tmp_path, monkeypatch):
    g = _base_benchmark_config(tmp_path)
    config = {
        "label": "demo",
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }
    run_dir = str(tmp_path / "benchmark" / "runs" / "001.demo")

    def _fake_first(local_g):
        pd.DataFrame(
            {
                "OCNany2spe": [3.0],
                "omegaCany2spe": [7.0],
            }
        ).to_csv(runtime.output_path(local_g, "cb_2.tsv"), sep="\t", index=False)

    def _fake_second(local_g):
        raise ValueError("boom")

    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_first)
    first = main_benchmark._run_single_config(g, config, run_dir)
    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_second)
    second = main_benchmark._run_single_config(g, config, run_dir)

    assert first["status"] == "pass"
    assert first["cb_rows"] == 1
    assert second["status"] == "fail"
    assert second["cb_rows"] == 0
    assert second["hit_rows"] == 0
    assert pd.isna(second["score_max"])
    assert os.path.exists(second["cb_tsv"]) is True
    assert pd.read_csv(second["cb_tsv"], sep="\t").loc[0, "omegaCany2spe"] == 7.0


def test_run_single_config_fails_when_requested_summary_columns_are_missing(tmp_path, monkeypatch):
    g = _base_benchmark_config(
        tmp_path,
        benchmark_score_column="typo_score",
    )
    config = {
        "label": "demo",
        "expectation_method": "codon_model",
        "asrv": "each",
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "pseudocount_mode": "none",
    }
    run_dir = str(tmp_path / "benchmark" / "runs" / "001.demo")

    def _fake_main_analyze(local_g):
        pd.DataFrame(
            {
                "OCNany2spe": [3.0],
                "omegaCany2spe": [7.0],
            }
        ).to_csv(runtime.output_path(local_g, "cb_2.tsv"), sep="\t", index=False)

    monkeypatch.setattr(main_benchmark.main_analyze, "main_analyze", _fake_main_analyze)
    result = main_benchmark._run_single_config(g, config, run_dir)

    assert result["status"] == "fail"
    assert 'benchmark_score_column "typo_score" was not found' in result["error_message"]
    assert Path(result["run_log"]).read_text(encoding="utf-8").count("Benchmark validation failure:") == 1


def test_main_benchmark_writes_logs_for_preparation_failures(tmp_path):
    g = _base_benchmark_config(
        tmp_path,
        benchmark_expectation_methods="urn",
        benchmark_nonsyn_recode_modes="3di20",
        benchmark_sa_asr_modes="direct",
        output_manifest=True,
    )

    with pytest.raises(ValueError, match="Benchmark failed"):
        main_benchmark.main_benchmark(g)

    summary = pd.read_csv(tmp_path / "benchmark" / "csubst_benchmark_summary.tsv", sep="\t")
    manifest = pd.read_csv(tmp_path / "benchmark" / "csubst_outputs.tsv", sep="\t")
    failed = summary.iloc[0]
    assert failed["status"] == "fail"
    assert os.path.exists(failed["run_log"])
    assert os.path.exists(failed["search_log"])
    assert Path(failed["run_log"]) == Path(failed["run_dir"]) / "benchmark_run.log"
    assert Path(failed["search_log"]) == Path(failed["run_dir"]) / "csubst.log"
    assert "requires --full_cds_alignment_file" in Path(failed["run_log"]).read_text(encoding="utf-8")
    log_rows = manifest.loc[
        manifest["output_kind"].isin(["benchmark_run_log", "benchmark_search_log"]),
        :,
    ]
    assert log_rows.shape[0] == 2
    assert (log_rows.loc[:, "file_exists"] == "Y").all()
    assert (manifest["output_kind"] == "benchmark_cb_tsv").sum() == 0


def test_main_benchmark_rejects_3di_codon_model_and_ignores_stale_cb_files(tmp_path, monkeypatch):
    g = _base_benchmark_config(
        tmp_path,
        benchmark_expectation_methods="codon_model",
        benchmark_nonsyn_recode_modes="3di20",
        benchmark_sa_asr_modes="translate",
        full_cds_alignment_file="full.fa",
        output_manifest=True,
    )
    def unexpected_analyze(g):
        pytest.fail('Incompatible benchmark must fail before inference')

    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', unexpected_analyze)
    run_dir = tmp_path / "benchmark" / "runs" / "001.exp-codon_model.asrv-each.recode-3di20.pc-none.sa-translate"
    run_dir.mkdir(parents=True, exist_ok=True)
    stale_cb = run_dir / "csubst_cb_2.tsv"
    pd.DataFrame(
        {
            "OCNany2spe": [3.0],
            "omegaCany2spe": [7.0],
        }
    ).to_csv(stale_cb, sep="\t", index=False)

    with pytest.raises(ValueError, match="Benchmark failed"):
        main_benchmark.main_benchmark(g)

    summary = pd.read_csv(tmp_path / "benchmark" / "csubst_benchmark_summary.tsv", sep="\t")
    manifest = pd.read_csv(tmp_path / "benchmark" / "csubst_outputs.tsv", sep="\t")
    failed = summary.iloc[0]
    assert failed["status"] == "fail"
    assert 'require --sa_asr_mode direct' in failed['error_message']
    assert failed["cb_rows"] == 0
    assert failed["hit_rows"] == 0
    assert pd.isna(failed["score_max"])
    assert stale_cb.exists() is True
    assert pd.read_csv(stale_cb, sep="\t").loc[0, "omegaCany2spe"] == 7.0
    assert (manifest["output_kind"] == "benchmark_cb_tsv").sum() == 0


def test_failed_benchmark_rerun_preserves_previous_results_and_logs(tmp_path, monkeypatch):
    g = _base_benchmark_config(tmp_path)
    config = main_benchmark._iter_benchmark_configs(g)[0]
    run_dir = tmp_path / 'benchmark' / 'runs' / ('001.' + config['label'])
    run_dir.mkdir(parents=True)
    old_cb = run_dir / 'csubst_cb_2.tsv'
    old_cb.write_text('OCNany2spe\tomegaCany2spe\n3\t7\n')
    (run_dir / 'benchmark_run.log').write_text('previous benchmark log\n')
    (run_dir / 'csubst.log').write_text('previous search log\n')
    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze',
                        lambda _g: (_ for _ in ()).throw(ValueError('rerun failed')))

    with pytest.raises(ValueError, match='Benchmark failed'):
        main_benchmark.main_benchmark(g)

    assert old_cb.read_text() == 'OCNany2spe\tomegaCany2spe\n3\t7\n'
    summary = pd.read_csv(tmp_path / 'benchmark' / 'csubst_benchmark_summary.tsv', sep='\t')
    assert summary.loc[0, 'cb_rows'] == 0
    assert summary.loc[0, 'hit_rows'] == 0
    assert pd.isna(summary.loc[0, 'score_max'])
    archived = list((run_dir / '.csubst_benchmark_history').iterdir())
    assert len(archived) == 1
    assert (archived[0] / 'benchmark_run.log').read_text() == 'previous benchmark log\n'
    assert (archived[0] / 'csubst.log').read_text() == 'previous search log\n'


@pytest.mark.parametrize('failure', ['symlink', 'file', 'first', 'second', 'interrupt'])
def test_benchmark_archive_failure_keeps_original_logs(tmp_path, monkeypatch, failure):
    g = _base_benchmark_config(tmp_path)
    root = tmp_path / 'benchmark'
    run_dir = root / 'runs' / ('001.' + main_benchmark._iter_benchmark_configs(g)[0]['label'])
    run_dir.mkdir(parents=True)
    logs = [run_dir / 'benchmark_run.log', run_dir / 'csubst.log']
    for path in logs:
        path.write_text('original ' + path.name)
    history = run_dir / '.csubst_benchmark_history'
    if failure == 'symlink':
        history.symlink_to(tmp_path, target_is_directory=True)
    elif failure == 'file':
        history.write_text('user file')
    else:
        replace = os.replace

        def fail_move(src, dst):
            if Path(src) == logs[0 if failure == 'first' else 1]:
                if failure == 'interrupt':
                    raise KeyboardInterrupt
                raise OSError('archive move failed')
            replace(src, dst)

        monkeypatch.setattr(os, 'replace', fail_move)
    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', lambda _g: pytest.fail('unexpected search'))
    expected = pytest.raises(KeyboardInterrupt) if failure == 'interrupt' else pytest.raises(ValueError, match='Benchmark failed')
    with expected:
        main_benchmark.main_benchmark(g)

    for path in logs:
        assert path.read_text() == 'original ' + path.name
    if failure == 'symlink':
        assert history.is_symlink() and list(tmp_path.iterdir()) == [root]
    elif failure == 'file':
        assert history.read_text() == 'user file'
    else:
        assert not list(history.iterdir())
    if failure == 'interrupt':
        assert not (root / 'csubst_benchmark_summary.tsv').exists()
        return
    row, = json.loads((root / 'csubst_benchmark_summary.json').read_text())['rows']
    assert row['status'] == 'fail' and row['elapsed_sec'] is None
    diagnostics = {Path(row['run_log']), Path(row['search_log'])}
    assert len(diagnostics) == 2 and diagnostics.isdisjoint(logs)
    for path in diagnostics:
        assert row['error_message'] in path.read_text()
    manifest = pd.read_csv(root / 'csubst_outputs.tsv', sep='\t')
    assert set(manifest.loc[manifest['status'] == 'fail', 'output_path'].map(Path)) == diagnostics
    assert set(logs).isdisjoint(manifest['output_path'].map(Path))


@pytest.mark.parametrize('prefix, content, error, keep_going', [
    pytest.param('csubst', '', 'EmptyDataError', True, id='empty'),
    pytest.param('csubst', 'OCNany2spe\tomegaCany2spe\n3\t6\x00.0\n', 'NUL', True, id='nul'),
    pytest.param('benchmark_run', 'OCNany2spe\tomegaCany2spe\n3\t"unfinished', 'ParserError', False, id='malformed-shared-log'),
])
def test_benchmark_unreadable_table_preserves_search_logs(tmp_path, monkeypatch, prefix, content, error, keep_going):
    g = _base_benchmark_config(tmp_path, output_prefix=prefix, benchmark_expectation_methods='codon_model,urn',
                               benchmark_keep_going=keep_going)
    root = tmp_path / 'benchmark'
    monkeypatch.setattr(main_benchmark, 'time', SimpleNamespace(time=iter([0, 2.5, 3, 4]).__next__))

    def analyze(local_g):
        print('diagnostic from search')
        table = content if local_g['expectation_method'] == 'codon_model' else 'OCNany2spe\tomegaCany2spe\n3\t7\n'
        Path(runtime.output_path(local_g, 'cb_2.tsv')).write_text(table)

    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', analyze)
    with pytest.raises(ValueError, match='Benchmark failed.*' + error):
        main_benchmark.main_benchmark(g)

    payload = json.loads((root / f'{prefix}_benchmark_summary.json').read_text())
    assert payload['counts'] == {'pass': int(keep_going), 'fail': 1}
    row = payload['rows'][0]
    run_dir = Path(row['run_dir'])
    assert Path(row['run_log']) == run_dir / 'benchmark_run.log'
    assert Path(row['search_log']) == run_dir / f'{prefix}.log'
    assert row['cb_tsv'] in row['error_message'] and error in row['error_message']
    for path in {row['run_log'], row['search_log']}:
        text = Path(path).read_text()
        assert 'diagnostic from search' in text and 'setup failed' not in text
        assert text.count('Benchmark validation failure:') == 1
        assert row['error_message'] in text and 'cb_2.tsv' in row['error_message']
    assert row['status'] == 'fail' and row['elapsed_sec'] == 2.5
    assert row['cb_rows'] == row['hit_rows'] == row['score_finite'] == 0
    assert row['score_column_found'] == row['ocn_column_found'] == 'N'
    assert row['score_max'] is row['score_median'] is None
    manifest = pd.read_csv(root / f'{prefix}_outputs.tsv', sep='\t')
    assert row['cb_tsv'] not in set(manifest['output_path'])


def test_benchmark_does_not_score_unchanged_previous_table(tmp_path, monkeypatch):
    g = _base_benchmark_config(tmp_path)
    config = main_benchmark._iter_benchmark_configs(g)[0]
    run_dir = tmp_path / 'benchmark' / 'runs' / ('001.' + config['label'])
    run_dir.mkdir(parents=True)
    old_cb = run_dir / 'csubst_cb_2.tsv'
    old_cb.write_text('OCNany2spe\tomegaCany2spe\n3\t7\n')
    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', lambda _g: None)

    result = main_benchmark._run_single_config(g, config, str(run_dir))

    assert result['status'] == 'fail'
    assert result['cb_rows'] == 0
    assert 'did not replace' in result['error_message']
    assert old_cb.read_text() == 'OCNany2spe\tomegaCany2spe\n3\t7\n'


def test_benchmark_run_log_collision_preserves_input(tmp_path):
    g = _base_benchmark_config(tmp_path)
    config = main_benchmark._iter_benchmark_configs(g)[0]
    run_dir = tmp_path / 'benchmark' / 'runs' / ('001.' + config['label'])
    run_dir.mkdir(parents=True)
    alignment = run_dir / 'benchmark_run.log'
    alignment.write_text('>A\nATG\n')
    with output_safety.output_context([('input --alignment_file', alignment)]):
        with pytest.raises(ValueError, match='must not overwrite input --alignment_file'):
            main_benchmark._run_single_config(g, config, str(run_dir))
    assert alignment.read_text() == '>A\nATG\n'


@pytest.mark.parametrize('keep_going, expected_runs', [(True, 2), (False, 1)])
def test_benchmark_failure_controls_continuation_not_final_status(tmp_path, monkeypatch, keep_going, expected_runs):
    g = _base_benchmark_config(tmp_path, benchmark_expectation_methods='codon_model,urn',
                               benchmark_keep_going=keep_going)
    called = []

    def analyze(local_g):
        called.append(local_g['expectation_method'])
        if local_g['expectation_method'] == 'codon_model':
            raise ValueError('first configuration fails')
        pd.DataFrame({'OCNany2spe': [3.0], 'omegaCany2spe': [7.0]}).to_csv(
            runtime.output_path(local_g, 'cb_2.tsv'), sep='\t', index=False)

    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', analyze)
    with pytest.raises(ValueError, match='Benchmark failed'):
        main_benchmark.main_benchmark(g)
    assert len(called) == expected_runs
    payload = json.loads((tmp_path / 'benchmark/csubst_benchmark_summary.json').read_text())
    assert payload['counts'] == {'pass': expected_runs - 1, 'fail': 1}


def test_all_successful_benchmarks_return_normally(tmp_path, monkeypatch):
    g = _base_benchmark_config(tmp_path)

    def analyze(local_g):
        pd.DataFrame({'OCNany2spe': [3.0], 'omegaCany2spe': [7.0]}).to_csv(
            runtime.output_path(local_g, 'cb_2.tsv'), sep='\t', index=False)

    monkeypatch.setattr(main_benchmark.main_analyze, 'main_analyze', analyze)
    main_benchmark.main_benchmark(g)
    payload = json.loads((tmp_path / 'benchmark/csubst_benchmark_summary.json').read_text())
    assert payload['counts'] == {'pass': 1, 'fail': 0}
