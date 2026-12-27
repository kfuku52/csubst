import gzip
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from csubst import main_doctor


_IQTREE_FILES = ("iqtree_treefile", "iqtree_state", "iqtree_rate", "iqtree_iqtree", "iqtree_log")
_FILE_CHECKS = {
    "alignment_file": "alignment_path",
    "rooted_tree_file": "tree_path",
    "foreground": "foreground_path",
    **{key: key for key in _IQTREE_FILES},
    "sa_state_cache_file": "sa_state_cache_file",
}


def _base_doctor_config(tmp_path, **overrides):
    iqtree_dir = tmp_path / "csubst_iqtree"
    iqtree_dir.mkdir(exist_ok=True)
    cfg = {
        "alignment_file": str(tmp_path / "alignment.fa"),
        "rooted_tree_file": str(tmp_path / "tree.nwk"),
        "foreground": str(tmp_path / "foreground.txt"),
        "fg_format": 1,
        "fg_stem_only": True,
        "iqtree_exe": "iqtree",
        "iqtree_treefile": str(iqtree_dir / "alignment.fa.treefile"),
        "iqtree_state": str(iqtree_dir / "alignment.fa.state"),
        "iqtree_rate": str(iqtree_dir / "alignment.fa.rate"),
        "iqtree_iqtree": str(iqtree_dir / "alignment.fa.iqtree"),
        "iqtree_log": str(iqtree_dir / "alignment.fa.log"),
        "nonsyn_recode": "no",
        "sa_asr_mode": "direct",
        "prostt5_model": "Rostlab/ProstT5",
        "prostt5_local_dir": "",
        "sa_state_cache": "auto",
        "sa_state_cache_file": str(tmp_path / "csubst_3di_state_cache.npz"),
        "check_iqtree_exe": False,
        "doctor_fail_level": "error",
        "outdir": str(tmp_path / "doctor"),
        "output_prefix": "csubst",
        "log_file": "",
    }
    cfg.update(overrides)
    return cfg


def _write_doctor_inputs(tmp_path, mismatch_taxa=False):
    (tmp_path / "alignment.fa").write_text(">s1\nATGATG\n>s2\nATGATA\n", encoding="utf-8")
    tree_text = "(s1:1,s2:1);\n"
    if mismatch_taxa:
        tree_text = "(s1:1,s3:1);\n"
    (tmp_path / "tree.nwk").write_text(tree_text, encoding="utf-8")
    (tmp_path / "foreground.txt").write_text("1\ts1\n", encoding="utf-8")
    iqtree_dir = tmp_path / "csubst_iqtree"
    iqtree_dir.mkdir(exist_ok=True)
    for suffix in ["treefile", "state", "rate", "iqtree", "log"]:
        (iqtree_dir / ("alignment.fa." + suffix)).write_text("stub\n", encoding="utf-8")


def test_main_doctor_writes_summary_outputs_for_valid_inputs(tmp_path):
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(tmp_path)

    main_doctor.main_doctor(g)

    summary_tsv = tmp_path / "doctor" / "csubst_doctor_summary.tsv"
    summary_json = tmp_path / "doctor" / "csubst_doctor_summary.json"
    manifest_tsv = tmp_path / "doctor" / "csubst_outputs.tsv"
    assert summary_tsv.exists() is True
    assert summary_json.exists() is True
    assert manifest_tsv.exists() is True
    df = pd.read_csv(summary_tsv, sep="\t")
    assert (df["status"] == "fail").sum() == 0
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["counts"]["fail"] == 0
    manifest_df = pd.read_csv(manifest_tsv, sep="\t")
    assert (manifest_df["output_kind"] == "doctor_summary_tsv").any()
    assert (manifest_df["output_kind"] == "doctor_summary_json").any()
    assert (manifest_df["output_kind"] == "output_manifest").any()


@pytest.mark.parametrize("contents, cause", [
    (b"elsewhere.nwk", "Newick"),
    (b"(s1,s2;", "Newick"),
    (b"\n ", "empty"),
    (b"(s1,\xff);", "UTF-8"),
])
def test_doctor_reports_invalid_rooted_tree(tmp_path, monkeypatch, contents, cause):
    monkeypatch.chdir(tmp_path)
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(tmp_path)
    Path("elsewhere.nwk").write_text("(s1,s2);", encoding="utf-8")
    Path(g["rooted_tree_file"]).write_bytes(contents)

    with pytest.raises(ValueError, match="Doctor checks found issues.*tree_parse"):
        main_doctor.main_doctor(g)

    report = tmp_path / "doctor/csubst_doctor_summary"
    df = pd.read_csv(report.with_suffix(".tsv"), sep="\t", keep_default_na=False)
    payload = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert df.to_dict("records") == payload["rows"]
    checks = df.set_index("check_name")
    assert checks.loc["tree_path", "status"] == "pass"
    failure = checks.loc["tree_parse"]
    assert failure["status"] == "fail" and failure["severity"] == "error"
    assert failure["path"] == g["rooted_tree_file"]
    assert "--rooted_tree_file" in failure["message"]
    assert cause.lower() in failure["message"].lower()
    assert "tree_rooted" not in checks.index and "tree_alignment_taxa" not in checks.index
    assert checks.loc["foreground_tree_mapping", "status"] == "skip"


def test_doctor_reports_unrooted_literal_tree_even_when_it_names_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "(s1,s2,s3);"
    Path(text).write_text("(s1,s2);", encoding="utf-8")
    path = tmp_path / "input.nwk"
    path.write_text(text, encoding="utf-8")
    rows = []

    summary = main_doctor._summarize_tree(rows, path)

    assert summary["leaf_names"] == ["s1", "s2", "s3"]
    assert [(row["check_name"], row["status"]) for row in rows] == [
        ("tree_path", "pass"), ("tree_rooted", "fail"),
        ("tree_leaf_names", "pass"), ("tree_nodes", "pass"),
    ]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_doctor_preserves_reports_on_partial_json(tmp_path, monkeypatch, error):
    _write_doctor_inputs(tmp_path)
    outdir = tmp_path / "doctor"
    outdir.mkdir()
    for name in ("csubst_doctor_summary.tsv", "csubst_doctor_summary.json", "csubst_outputs.tsv"):
        (outdir / name).write_text("old " + name)
    before = {path: path.read_bytes() for path in outdir.iterdir()}

    def fail_dump(payload, handle, **kwargs):
        handle.write("{")
        raise error("interrupted write")

    monkeypatch.setattr(json, "dump", fail_dump)
    with pytest.raises(error, match="interrupted write"):
        main_doctor.main_doctor(_base_doctor_config(tmp_path))
    assert {path: path.read_bytes() for path in outdir.iterdir()} == before


@pytest.mark.parametrize("level", ["error", "warning"])
def test_doctor_checks_explicit_iqtree_inputs_without_alignment(tmp_path, level):
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(
        tmp_path, alignment_file="", doctor_fail_level=level,
        iqtree_rate=str(tmp_path / "missing.rate"), iqtree_treefile=str(tmp_path),
    )

    with pytest.raises(ValueError, match="Doctor checks found issues") as exc:
        main_doctor.main_doctor(g)

    report = tmp_path / "doctor/csubst_doctor_summary"
    df = pd.read_csv(report.with_suffix(".tsv"), sep="\t", keep_default_na=False)
    payload = json.loads(report.with_suffix(".json").read_text())
    assert list(df.columns) == ["check_name", "severity", "status", "path", "message"]
    assert df.to_dict("records") == payload["rows"]
    assert df["check_name"][:3].tolist() == ["alignment_path", "iqtree_treefile", "iqtree_rate"]
    checks = df.set_index("check_name")
    assert checks.loc["alignment_path", "path"] == ""
    assert checks.loc["iqtree_treefile", "status"] == "fail"
    assert "not a regular file" in checks.loc["iqtree_treefile", "message"]
    assert checks.loc["iqtree_rate", "status"] == "warn"
    for name in ("iqtree_state", "iqtree_iqtree", "iqtree_log", "tree_rooted",
                 "foreground_trait_PLACEHOLDER_matches", "nonsyn_recode"):
        assert checks.loc[name, "status"] == "pass"
    assert "alignment_path" in str(exc.value) and "iqtree_treefile" in str(exc.value)
    assert ("iqtree_rate" in str(exc.value)) == (level == "warning")
    assert "iqtree_exe_check" not in str(exc.value)


@pytest.mark.parametrize("cache_mode", ["yes", "auto"])
def test_main_doctor_rejects_directories_before_parsing(tmp_path, cache_mode):
    g = _base_doctor_config(tmp_path, nonsyn_recode="3di20", sa_state_cache=cache_mode)
    for key in _FILE_CHECKS:
        Path(g[key]).mkdir()

    with pytest.raises(ValueError, match="Doctor checks found issues"):
        main_doctor.main_doctor(g)

    df = pd.read_csv(tmp_path / "doctor/csubst_doctor_summary.tsv", sep="\t")
    failures = df.loc[df["status"] == "fail"].set_index("check_name")
    assert set(failures.index) == set(_FILE_CHECKS.values())
    for key, check in _FILE_CHECKS.items():
        assert failures.loc[check, "path"] == g[key]
        assert failures.loc[check, "severity"] == "error"
        assert "not a regular file" in failures.loc[check, "message"]


def test_main_doctor_accepts_symlinks_to_regular_files(tmp_path):
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(
        tmp_path, nonsyn_recode="3di20", sa_state_cache="yes",
        sa_backend="prostt5", prostt5_local_dir=str(tmp_path), doctor_fail_level="warning",
    )
    Path(g["sa_state_cache_file"]).touch()
    for key in _FILE_CHECKS:
        link = tmp_path / key
        link.symlink_to(g[key])
        g[key] = str(link)

    main_doctor.main_doctor(g)

    df = pd.read_csv(tmp_path / "doctor/csubst_doctor_summary.tsv", sep="\t").set_index("check_name")
    checks = [*_FILE_CHECKS.values(), "prostt5_local_dir", "tree_alignment_taxa", "foreground_traits"]
    assert df.loc[checks, "status"].eq("pass").all()


def test_main_doctor_raises_after_writing_summary_for_taxon_mismatch(tmp_path):
    _write_doctor_inputs(tmp_path, mismatch_taxa=True)
    g = _base_doctor_config(tmp_path)
    outdir = tmp_path / "doctor"
    outdir.mkdir()
    summary_tsv = outdir / "csubst_doctor_summary.tsv"
    summary_json = outdir / "csubst_doctor_summary.json"
    summary_tsv.write_text("old")
    summary_tsv.chmod(0o600)
    summary_json.hardlink_to(summary_tsv)

    with pytest.raises(ValueError, match="Doctor checks found issues"):
        main_doctor.main_doctor(g)

    assert not summary_tsv.samefile(summary_json)
    assert json.loads(summary_json.read_text())["counts"]["fail"] > 0
    manifest = pd.read_csv(outdir / "csubst_outputs.tsv", sep="\t").set_index("output_file")
    for report in (summary_tsv, summary_json):
        assert report.stat().st_mode & 0o777 == 0o600
        assert manifest.loc[report.name, "file_size_bytes"] == report.stat().st_size
    df = pd.read_csv(summary_tsv, sep="\t")
    row = df.loc[df["check_name"] == "tree_alignment_taxa", :].iloc[0]
    assert row["status"] == "fail"


@pytest.mark.parametrize('tree_text', ['(s1:1,s2:1);', "('s1 description':1,s2:1);"])
def test_doctor_matches_description_and_identifier_aliases(tmp_path, tree_text):
    _write_doctor_inputs(tmp_path)
    (tmp_path / 'alignment.fa').write_text('>s1 description\nATGATG\n>s2\tother text\nATGATA\n')
    (tmp_path / 'tree.nwk').write_text(tree_text)
    g = _base_doctor_config(tmp_path, foreground=None)
    main_doctor.main_doctor(g)
    df = pd.read_csv(tmp_path / 'doctor/csubst_doctor_summary.tsv', sep='\t')
    assert df.loc[df['check_name'] == 'tree_alignment_taxa', 'status'].tolist() == ['pass']


def test_doctor_rejects_duplicate_identifiers_with_different_descriptions(tmp_path):
    _write_doctor_inputs(tmp_path)
    (tmp_path / 'alignment.fa').write_text('>s1 first\nATGATG\n>s1 second\nATGATA\n')
    with pytest.raises(ValueError, match='Duplicate FASTA'):
        main_doctor.main_doctor(_base_doctor_config(tmp_path))


def test_doctor_rejects_nul_in_otherwise_in_frame_alignment(tmp_path):
    _write_doctor_inputs(tmp_path)
    path = tmp_path / "alignment.fa"
    path.write_bytes(b">s1\nATGATG\n>s2\nATGAT\0\n")

    with pytest.raises(ValueError, match="alignment_parse.*NUL"):
        main_doctor.main_doctor(_base_doctor_config(tmp_path))

    report = pd.read_csv(tmp_path / "doctor/csubst_doctor_summary.tsv", sep="\t").set_index("check_name")
    assert report.loc["alignment_parse", "status"] == "fail"
    assert f"{path} at line 4" in report.loc["alignment_parse", "message"]
    assert "alignment_codon_frame" not in report.index


@pytest.mark.parametrize("tail, status, message", [
    ("CTA", "pass", "Alignment length is a multiple of 3 (2 codons)."),
    ("CT", "fail", "Alignment length is not a multiple of 3."),
])
def test_summarize_wrapped_gzip_alignment(tmp_path, tail, status, message):
    path = tmp_path / "alignment.fa.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(f"> z first  \r\nA T\tG\r\n{tail}\r\n>a\tsecond\r\nATG{tail}\r\n")
    rows = []
    length = 3 + len(tail)
    assert main_doctor._summarize_alignment(rows, "alignment", path) == {
        "path": str(path),
        "num_sequences": 2,
        "alignment_length": length,
        "names": ["z first", "a\tsecond"],
    }
    assert [(r["check_name"], r["status"], r["message"]) for r in rows] == [
        ("alignment_path", "pass", "Alignment file exists."),
        ("alignment_records", "pass", "Parsed 2 sequences."),
        ("alignment_lengths", "pass", f"Alignment length = {length} nt."),
        ("alignment_codon_frame", status, message),
    ]


@pytest.mark.parametrize("fasta, check, message", [
    ("\n", "records", "Alignment contained no FASTA records."),
    (">a\n>b\n", "lengths", "Alignment length should be > 0."),
    (">a\nAAAAAAAAAA\n>b\nAT\n>c\nAT\n", "lengths", "Sequences do not share the same length: 2,10."),
    (">z one\nATG\n>a\nATG\n>z\ttwo\nATG\n>a\nATG\n", "parse",
     'Failed to parse FASTA: Duplicate FASTA header "z" found.'),
    (">a one\nATG\n>a two\nATG\n> \n", "parse",
     "Failed to parse FASTA: Invalid FASTA header in {path} at line 5: sequence name is empty."),
    ("ATG\n", "parse",
     "Failed to parse FASTA: Invalid FASTA format in {path} at line 1: sequence line appeared before header."),
])
def test_summarize_alignment_errors(tmp_path, fasta, check, message):
    path = tmp_path / "alignment.fa"
    path.write_text(fasta, encoding="utf-8")
    rows = []
    assert main_doctor._summarize_alignment(rows, "alignment", path) is None
    assert all(row["status"] == "pass" for row in rows[:-1])
    assert rows[-1] == {
        "check_name": f"alignment_{check}",
        "severity": "error",
        "status": "fail",
        "path": str(path),
        "message": message.format(path=path),
    }


def test_doctor_rejects_unrelated_version_even_with_existing_inputs(tmp_path, monkeypatch):
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(tmp_path, check_iqtree_exe=True, iqtree_exe="other-tool")

    def run(args, **kwargs):
        assert args == ["other-tool", "--version"]
        return subprocess.CompletedProcess(args, 0, b"Python 3.14.7\n", b"")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="Doctor checks found issues.*iqtree_exe_check"):
        main_doctor.main_doctor(g)

    payload = json.loads((tmp_path / "doctor/csubst_doctor_summary.json").read_text())
    row = next(r for r in payload["rows"] if r["check_name"] == "iqtree_exe_check")
    assert row["status"] == "fail" and row["severity"] == "error"
    assert row["path"] == "other-tool"
    assert "--iqtree_exe" in row["message"] and "other-tool" in row["message"]
    assert "Python" not in row["message"]


def test_main_doctor_warning_level_allows_explicitly_skipped_optional_checks(tmp_path):
    _write_doctor_inputs(tmp_path)
    g = _base_doctor_config(
        tmp_path,
        doctor_fail_level="warning",
        check_iqtree_exe=False,
    )

    main_doctor.main_doctor(g)

    summary_tsv = tmp_path / "doctor" / "csubst_doctor_summary.tsv"
    df = pd.read_csv(summary_tsv, sep="\t")
    row = df.loc[df["check_name"] == "iqtree_exe_check", :].iloc[0]
    assert row["status"] == "skip"


def test_main_doctor_treats_string_zero_foreground_rows_as_background(tmp_path):
    _write_doctor_inputs(tmp_path)
    (tmp_path / "foreground.txt").write_text("name\ttraitA\ns1\tFG1\ns2\t0\n", encoding="utf-8")
    g = _base_doctor_config(tmp_path, fg_format=2)

    main_doctor.main_doctor(g)

    summary_tsv = tmp_path / "doctor" / "csubst_doctor_summary.tsv"
    df = pd.read_csv(summary_tsv, sep="\t")
    row = df.loc[df["check_name"] == "foreground_trait_traitA_matches", :].iloc[0]
    assert row["status"] == "pass"
    assert "matched 1 leaves" in row["message"]


def _check_foreground_parse_failure(tmp_path, path, fg_format):
    with pytest.raises(ValueError, match="Doctor checks found issues.*foreground_parse"):
        main_doctor.main_doctor(_base_doctor_config(tmp_path, foreground=str(path), fg_format=fg_format))

    report = tmp_path / "doctor/csubst_doctor_summary"
    df = pd.read_csv(report.with_suffix(".tsv"), sep="\t", keep_default_na=False)
    payload = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert df.to_dict("records") == payload["rows"]
    assert payload["counts"]["fail"] == 1
    error = df.set_index("check_name").loc["foreground_parse"]
    assert error["status"] == "fail" and error["path"] == str(path)
    assert "--foreground" in error["message"]
    assert "foreground_traits" not in df["check_name"].values
    manifest = pd.read_csv(tmp_path / "doctor/csubst_outputs.tsv", sep="\t")
    assert {"doctor_summary_tsv", "doctor_summary_json", "output_manifest"} <= set(manifest["output_kind"])
    return error["message"]


@pytest.mark.parametrize("contents", [
    "taxon\tname\ns1\t1\n",
    "taxon\tx\tx\ns1\t1\t2\n",
    "taxon\t\ns1\t1\n",
])
def test_doctor_reports_ambiguous_trait_headers(tmp_path, contents):
    _write_doctor_inputs(tmp_path)
    path = tmp_path / "foreground.txt"
    path.write_text(contents, encoding="utf-8")
    message = _check_foreground_parse_failure(tmp_path, path, fg_format=2)
    assert "--fg_format 2" in message


@pytest.mark.parametrize("fg_format, filename, data, reason", [
    (1, "foreground.txt", b"1\ts1\0x\n", "NUL"),
    (2, "foreground.txt.gz", gzip.compress(b"taxon\ttrait\0x\ns1\t1\n"), "NUL"),
    (1, "foreground.txt.gz", b"not gzip", "gzip"),
    (2, "foreground.txt.gz", gzip.compress(b"taxon\ttrait\ns1\t1\n")[:-4], "gzip"),
], ids=["plain-nul", "gzip-nul", "bad-header", "truncated"])
def test_doctor_reports_invalid_foreground_input(tmp_path, fg_format, filename, data, reason):
    _write_doctor_inputs(tmp_path)
    path = tmp_path / filename
    path.write_bytes(data)
    message = _check_foreground_parse_failure(tmp_path, path, fg_format)
    assert str(path) in message and reason in message


@pytest.mark.parametrize("rows, count", [
    ("1\ts|s2\n", 1),
    ("1\t(?i)S1\n", 1),
    ("1\ts[12]\n1\ts1\n2\ts1\n", 2),
])
def test_doctor_counts_distinct_whole_leaf_matches(tmp_path, rows, count):
    _write_doctor_inputs(tmp_path)
    (tmp_path / "foreground.txt").write_text(rows + "0\t[\n", encoding="utf-8")

    main_doctor.main_doctor(_base_doctor_config(tmp_path))

    df = pd.read_csv(tmp_path / "doctor/csubst_doctor_summary.tsv", sep="\t").set_index("check_name")
    row = df.loc["foreground_trait_PLACEHOLDER_matches"]
    assert row["status"] == "pass"
    assert f"matched {count} leaves" in row["message"]
    assert "foreground_trait_PLACEHOLDER_regex" not in df.index


def test_doctor_reports_invalid_regex_and_unmatched_patterns_together(tmp_path):
    _write_doctor_inputs(tmp_path)
    path = tmp_path / "foreground.txt"
    path.write_text("name\ttraitA\n[\t1\ns1\t1\n*\t2\ns3\t2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Doctor checks found issues"):
        main_doctor.main_doctor(_base_doctor_config(tmp_path, fg_format=2))

    df = pd.read_csv(tmp_path / "doctor/csubst_doctor_summary.tsv", sep="\t").set_index("check_name")
    error = df.loc["foreground_trait_traitA_regex"]
    assert error["status"] == "fail" and error["path"] == str(path)
    assert "[ (unterminated character set at position 0)" in error["message"]
    assert "* (nothing to repeat at position 0)" in error["message"]
    matches = df.loc["foreground_trait_traitA_matches"]
    assert matches["status"] == "warn"
    assert "matched 1 leaves but had unmatched patterns: s3" in matches["message"]
