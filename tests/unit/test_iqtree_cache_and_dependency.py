import gzip
import hashlib
import os
import pathlib
import subprocess

import pytest

from csubst import parser_iqtree
from csubst import parser_misc
from csubst import runtime
from csubst import ete


def test_infer_iqtree_output_prefix_from_alignment_uses_shared_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    observed = parser_iqtree._infer_iqtree_output_prefix_from_alignment("input.fa.gz")
    assert os.path.dirname(observed) == str((tmp_path / "csubst_iqtree").resolve())
    assert os.path.basename(observed).startswith("input.fa.gz.")
    uncompressed = parser_iqtree._infer_iqtree_output_prefix_from_alignment("input.fa")
    assert os.path.basename(uncompressed).startswith("input.fa.")
    assert uncompressed != observed


def test_infer_iqtree_output_prefix_is_stable_when_work_directory_moves(tmp_path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first = runtime.infer_iqtree_output_prefix(
        alignment_file=first_root / "inputs" / "alignment.fa.gz",
        iqtree_outdir=first_root / "csubst_iqtree",
        base_dir=first_root,
    )
    second = runtime.infer_iqtree_output_prefix(
        alignment_file=second_root / "inputs" / "alignment.fa.gz",
        iqtree_outdir=second_root / "csubst_iqtree",
        base_dir=second_root,
    )
    assert os.path.basename(first) == os.path.basename(second)


def test_check_intermediate_files_infer_uses_shared_iqtree_dir_for_gz_alignment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prefix = parser_iqtree._infer_iqtree_output_prefix_from_alignment("alignment.fa.gz")
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    for ext in ["iqtree", "log", "rate", "state", "treefile"]:
        pathlib.Path(prefix + "." + ext).write_text("x\n", encoding="utf-8")
    g = {
        "alignment_file": "alignment.fa.gz",
        "iqtree_iqtree": "infer",
        "iqtree_log": "infer",
        "iqtree_rate": "infer",
        "iqtree_state": "infer",
        "iqtree_treefile": "infer",
    }
    out, all_exist = parser_iqtree.check_intermediate_files(g)
    assert all_exist is True
    assert out["path_iqtree_iqtree"] == str(prefix) + ".iqtree"
    assert out["path_iqtree_log"] == str(prefix) + ".log"
    assert out["path_iqtree_rate"] == prefix + ".rate"
    assert out["path_iqtree_state"] == str(prefix) + ".state"
    assert out["path_iqtree_treefile"] == str(prefix) + ".treefile"


def _intermediate_inputs(tmp_path, *, inferred=False, missing="state", alignment="input.fa"):
    g = dict(infile_type="iqtree", alignment_file=alignment, iqtree_outdir=str(tmp_path), iqtree_redo=False)
    prefix = runtime.infer_iqtree_output_prefix(g["alignment_file"], tmp_path) if inferred else tmp_path / "fit"
    for ext in ("iqtree", "log", "rate", "state", "treefile"):
        path = pathlib.Path(f"{prefix}.{ext}")
        if ext != missing:
            path.touch()
        g[f"iqtree_{ext}"] = "infer" if inferred else str(path)
    return g, pathlib.Path(f"{prefix}.{missing}")


@pytest.mark.parametrize("inferred", [False, True], ids=["explicit", "inferred"])
@pytest.mark.parametrize("ext", ["iqtree", "log", "rate", "state", "treefile"])
def test_check_intermediate_files_rejects_directory(tmp_path, inferred, ext):
    g, path = _intermediate_inputs(tmp_path, inferred=inferred, missing=ext)
    path.mkdir()
    with pytest.raises(ValueError, match="not a regular file") as exc:
        parser_iqtree.check_intermediate_files(g)
    assert str(path) in str(exc.value)


def test_check_intermediate_files_accepts_regular_symlink(tmp_path):
    g, state = _intermediate_inputs(tmp_path)
    target = tmp_path / "target"
    target.touch()
    state.symlink_to(target)
    out, complete = parser_iqtree.check_intermediate_files(g)
    assert complete is True
    assert out["path_iqtree_state"] == str(state)


@pytest.mark.parametrize("missing_log", [False, True])
def test_check_intermediate_files_rejects_directory_symlink(tmp_path, missing_log):
    g, state = _intermediate_inputs(tmp_path)
    state.symlink_to(tmp_path, target_is_directory=True)
    if missing_log:
        os.unlink(g["iqtree_log"])
    with pytest.raises(ValueError, match="not a regular file") as exc:
        parser_iqtree.check_intermediate_files(g)
    assert str(state) in str(exc.value)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_check_intermediate_files_rejects_fifo(tmp_path):
    g, state = _intermediate_inputs(tmp_path, inferred=True)
    os.mkfifo(state)
    with pytest.raises(ValueError, match="not a regular file") as exc:
        parser_iqtree.check_intermediate_files(g)
    assert str(state) in str(exc.value)


@pytest.mark.parametrize("redo", [False, True])
def test_missing_or_forced_iqtree_inputs_trigger_refit(tmp_path, monkeypatch, redo):
    g, state = _intermediate_inputs(tmp_path)
    g["iqtree_redo"] = redo
    if redo:
        state.mkdir()
    calls = []
    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: None)
    monkeypatch.setattr(parser_iqtree, "run_iqtree_ancestral", lambda g, **kwargs: calls.append(g))
    parser_misc.generate_intermediate_files(g)
    assert calls == [g]


def _gzip_inputs(tmp_path, *, inferred=True):
    alignment = tmp_path / "alignment.fa.gz"
    alignment.write_bytes(gzip.compress(b">A\r\nAAA\r\n>B\r\nAAG\r\n", mtime=1))
    g, state = _intermediate_inputs(tmp_path, inferred=inferred, alignment=str(alignment))
    state.touch()
    g.update(rooted_tree=ete.PhyloNode("(A:1,B:1)R;", format=1), iqtree_model="ECMK07+F+R4")
    g, complete = parser_iqtree.check_intermediate_files(g)
    assert complete
    pathlib.Path(g["path_iqtree_iqtree"]).write_text("Model of substitution: ECMK07+F+R4\n")
    return g, alignment


@pytest.mark.parametrize("cache", ["inferred", "explicit", "missing", "redo", "no_manifest", "bad_manifest"])
def test_corrupt_gzip_precedes_fit_and_cache_use(tmp_path, monkeypatch, cache):
    g, alignment = _gzip_inputs(tmp_path, inferred=cache != "explicit")
    if cache not in ("explicit", "no_manifest"):
        manifest = pathlib.Path(parser_iqtree._write_iqtree_manifest(g))
        if cache == "bad_manifest":
            manifest.write_text("{")
    if cache == "missing":
        pathlib.Path(g["path_iqtree_state"]).unlink()
    g["iqtree_redo"] = cache == "redo"
    data = bytearray(alignment.read_bytes())
    data[-8] ^= 1  # Corrupt only the CRC, leaving the FASTA content intact.
    alignment.write_bytes(data)

    def unexpected(*args, **kwargs):
        pytest.fail("Started reading or fitting IQ-TREE outputs with a corrupt alignment")

    for name in ("read_iqtree", "check_iqtree_dependency", "run_iqtree_ancestral"):
        monkeypatch.setattr(parser_iqtree, name, unexpected)
    with pytest.raises(ValueError, match="(?i)gzip") as exc:
        parser_misc.generate_intermediate_files(g)
    assert str(alignment) in str(exc.value)


def test_unreadable_gzip_is_an_input_error_before_cache_reuse(tmp_path, monkeypatch):
    g, alignment = _gzip_inputs(tmp_path)
    parser_iqtree._write_iqtree_manifest(g)
    denied = PermissionError("Permission denied")

    def deny_read(path, *args, **kwargs):
        assert pathlib.Path(path) == alignment
        raise denied

    monkeypatch.setattr(gzip, "open", deny_read)
    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: pytest.fail("unexpected refit"))
    with pytest.raises(ValueError, match="Permission denied") as exc:
        parser_misc.generate_intermediate_files(g)
    assert str(alignment) in str(exc.value)
    assert exc.value.__cause__ is denied


@pytest.mark.parametrize("inferred", [True, False], ids=["manifest", "explicit"])
def test_gzip_cache_hit_reads_decompressed_bytes_once(tmp_path, monkeypatch, inferred):
    g, alignment = _gzip_inputs(tmp_path, inferred=inferred)
    if inferred:
        parser_iqtree._write_iqtree_manifest(g)
    else:
        # Explicit files keep their reported model without a manifest.
        g["iqtree_model"] = "MG"
    content = gzip.decompress(alignment.read_bytes())
    assert parser_iqtree._sha256_alignment_content(alignment) == hashlib.sha256(content).hexdigest()
    alignment.write_bytes(gzip.compress(content, mtime=2))
    opened = []
    original_open = gzip.open

    def count_open(path, *args, **kwargs):
        opened.append(pathlib.Path(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(gzip, "open", count_open)
    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: pytest.fail("unexpected refit"))
    parser_misc.generate_intermediate_files(g)
    assert opened == [alignment]


@pytest.mark.parametrize("change", ["alignment", "bad_manifest", "no_manifest"])
def test_valid_gzip_with_stale_cache_still_refits(tmp_path, monkeypatch, change):
    g, alignment = _gzip_inputs(tmp_path)
    manifest = pathlib.Path(parser_iqtree._write_iqtree_manifest(g))
    if change == "alignment":
        alignment.write_bytes(gzip.compress(b">A\nAAA\n>B\nAAA\n"))
    elif change == "bad_manifest":
        manifest.write_text("{")
    else:
        manifest.unlink()
    calls = []
    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: calls.append("check"))
    monkeypatch.setattr(parser_iqtree, "run_iqtree_ancestral", lambda g, **kwargs: calls.append("fit"))
    parser_misc.generate_intermediate_files(g)
    assert calls == ["check", "fit"]


def test_dataset_manifest_hashes_literal_newick_despite_matching_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g, alignment = _gzip_inputs(tmp_path)
    newick = "(A:1,B:1)literal;"
    tree_path = tmp_path / "tree.nwk"
    tree_path.write_text(newick)
    (tmp_path / newick).write_text("(A:9,B:9)other;")

    manifest = parser_iqtree.write_dataset_iqtree_manifest(
        alignment, tree_path, g["path_iqtree_iqtree"], g["path_iqtree_state"]
    )
    observed = pathlib.Path(manifest).read_bytes()
    g["rooted_tree"] = ete.parse_newick_text(newick)
    expected = pathlib.Path(parser_iqtree._write_iqtree_manifest(g)).read_bytes()
    assert observed == expected


def test_dataset_manifest_rejects_filename_as_newick_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g, alignment = _gzip_inputs(tmp_path)
    manifest = pathlib.Path(parser_iqtree._write_iqtree_manifest(g))
    original = manifest.read_bytes()
    tree_path = tmp_path / "tree.nwk"
    tree_path.write_text("other.nwk")
    (tmp_path / "other.nwk").write_text("(A:9,B:9)other;")

    with pytest.raises(ValueError, match="Invalid Newick in dataset tree") as exc:
        parser_iqtree.write_dataset_iqtree_manifest(
            alignment, tree_path, g["path_iqtree_iqtree"], g["path_iqtree_state"]
        )
    assert str(tree_path) in str(exc.value)
    assert manifest.read_bytes() == original


def test_iqtree_manifest_invalidates_reuse_when_alignment_changes(tmp_path):
    alignment = tmp_path / "alignment.fa"
    alignment.write_text(">A\nAAA\n>B\nAAA\n", encoding="utf-8")
    state_path = tmp_path / "alignment.state"
    g = {
        "alignment_file": str(alignment),
        "path_iqtree_state": str(state_path),
        "rooted_tree": ete.PhyloNode("(A:1,B:1)R;", format=1),
        "iqtree_exe": "/usr/bin/false",
        "iqtree_version": "2.3.6",
        "iqtree_model": "MG",
        "genetic_code": 1,
        "threads": 2,
    }
    parser_iqtree._write_iqtree_manifest(g)
    compatible, reason = parser_iqtree.is_iqtree_manifest_compatible(g)
    assert compatible is True
    assert reason == ""
    alignment.write_text(">A\nAAA\n>B\nAAG\n", encoding="utf-8")
    compatible, reason = parser_iqtree.is_iqtree_manifest_compatible(g)
    assert compatible is False
    assert "changed" in reason


def test_iqtree_manifest_ignores_location_runtime_version_and_threads(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    alignment = first_dir / "alignment.fa"
    alignment.write_text(">A\nAAA\n>B\nAAA\n", encoding="utf-8")
    state_path = first_dir / "alignment.state"
    rooted_tree = ete.PhyloNode("(A:1,B:1)R;", format=1)
    g = {
        "alignment_file": str(alignment),
        "path_iqtree_state": str(state_path),
        "rooted_tree": rooted_tree,
        "iqtree_exe": "/first/iqtree",
        "iqtree_version": "2.3.6",
        "iqtree_model": "MG",
        "genetic_code": 1,
        "threads": 2,
    }
    parser_iqtree._write_iqtree_manifest(g)
    moved_alignment = second_dir / alignment.name
    moved_alignment.write_bytes(alignment.read_bytes())
    moved_state = second_dir / state_path.name
    moved_manifest = second_dir / (state_path.name + ".csubst-manifest.json")
    moved_manifest.write_bytes((first_dir / moved_manifest.name).read_bytes())
    moved_g = dict(g)
    moved_g.update({
        "alignment_file": str(moved_alignment),
        "path_iqtree_state": str(moved_state),
        "iqtree_exe": "/second/iqtree",
        "iqtree_version": "3.0.1",
        "threads": 16,
    })
    compatible, reason = parser_iqtree.is_iqtree_manifest_compatible(moved_g)
    assert compatible is True
    assert reason == ""


def test_parse_iqtree_version_text_for_v2_and_v3():
    v2_txt = "IQ-TREE multicore version 2.3.6 for MacOS Intel 64-bit built Aug  4 2024"
    v3_txt = "IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025"
    assert parser_iqtree._parse_iqtree_version_text(v2_txt) == ("2.3.6", 2)
    assert parser_iqtree._parse_iqtree_version_text(v3_txt) == ("3.0.1", 3)


def test_detect_iqtree_output_version_handles_non_utf8_iqtree_file(tmp_path):
    iqtree_file = tmp_path / "sample.iqtree"
    iqtree_file.write_bytes(b"\xff\xfeIQ-TREE multicore version 2.3.6 for Linux 64-bit\n")
    g = {"path_iqtree_iqtree": str(iqtree_file), "path_iqtree_log": str(tmp_path / "missing.log")}
    out = parser_iqtree.detect_iqtree_output_version(g)
    assert out["iqtree_output_version"] == "2.3.6"
    assert out["iqtree_output_version_major"] == 2


def test_is_version_at_least_handles_numeric_versions():
    assert parser_iqtree._is_version_at_least("2.0.0", "2.0.0")
    assert parser_iqtree._is_version_at_least("2.3.6", "2.0.0")
    assert parser_iqtree._is_version_at_least("3.0.0", "2.0.0")
    assert not parser_iqtree._is_version_at_least("1.6.12", "2.0.0")


def _mock_iqtree_version(monkeypatch, stdout=b"", stderr=b"", returncode=0):
    def run(args, **kwargs):
        assert args == ["iqtree", "--version"]
        return subprocess.CompletedProcess(args, returncode, stdout, stderr)

    monkeypatch.setattr(parser_iqtree.subprocess, "run", run)


@pytest.mark.parametrize("stdout", [b"", b"IQ-TREE version 3.0.1"])
def test_check_iqtree_dependency_rejects_nonzero_exit(monkeypatch, stdout):
    _mock_iqtree_version(monkeypatch, stdout=stdout, returncode=1)
    with pytest.raises(AssertionError, match="iqtree PATH cannot be found"):
        parser_iqtree.check_iqtree_dependency({"iqtree_exe": "iqtree"})


@pytest.mark.parametrize("error, message", [
    (FileNotFoundError(), "iqtree PATH cannot be found"),
    (PermissionError("Permission denied"), "Permission denied"),
])
def test_check_iqtree_dependency_reports_launch_errors(monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(parser_iqtree.subprocess, "run", fail)
    with pytest.raises(AssertionError, match=message) as exc:
        parser_iqtree.check_iqtree_dependency({"iqtree_exe": "/bin/my-iqtree"})
    assert "/bin/my-iqtree" in str(exc.value)
    assert exc.value.__cause__ is error


@pytest.mark.parametrize("stdout, stderr, version, major", [
    (b"\xff\xfeIQ-TREE multicore version 2.3.6\n", b"", "2.3.6", 2),
    (b"IQ-TREE version 2.0.0", b"", "2.0.0", 2),
    (b"IQ-TREE 3", b"", "3", 3),
    (b"Python 3.14\n", b"\xffIQ-TREE parallel version 2.2.2.6 for Linux 64-bit", "2.2.2.6", 2),
    (b"build 2025\nIQ-TREE MPI version 3.0.1", b"", "3.0.1", 3),
])
def test_check_iqtree_dependency_recognizes_banners(monkeypatch, stdout, stderr, version, major):
    _mock_iqtree_version(monkeypatch, stdout, stderr)
    g = {"iqtree_exe": "iqtree"}
    parser_iqtree.check_iqtree_dependency(g)
    assert g["iqtree_version"] == version
    assert g["iqtree_version_major"] == major


@pytest.mark.parametrize("output", [
    b"Python 3.14.7", b"3.0.1", b"NotIQ-TREE version 3.1", b"IQ-TREE build 2025",
    b"IQ-TREE 64-bit build 2025", b"IQ-TREE version\n3.0.1", b"Tool 4 supports IQ-TREE 3", b"",
])
def test_check_iqtree_dependency_requires_banner(monkeypatch, output):
    _mock_iqtree_version(monkeypatch, stdout=output, stderr=b"external diagnostic 42")
    g = {"iqtree_exe": "iqtree"}
    with pytest.raises(AssertionError, match="--iqtree_exe") as exc:
        parser_iqtree.check_iqtree_dependency(g)
    assert "IQ-TREE" in str(exc.value) and "external diagnostic" not in str(exc.value)
    assert "iqtree_version" not in g and "iqtree_version_major" not in g


def test_check_iqtree_dependency_rejects_old_version(monkeypatch):
    _mock_iqtree_version(monkeypatch, stdout=b"IQ-TREE multicore version 1.6.12 for Linux 64-bit")
    with pytest.raises(AssertionError, match=r"IQ-TREE version \(1\.6\.12\) should be 2\.0\.0 or greater"):
        parser_iqtree.check_iqtree_dependency({"iqtree_exe": "iqtree"})
