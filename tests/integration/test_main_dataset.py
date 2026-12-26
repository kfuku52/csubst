import gzip
import json
import os
from pathlib import Path
import shutil
import stat

import pytest

from csubst import main_dataset
from csubst import output_safety
from csubst import runtime


def _prepare_dataset_with_manifest(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name, content in {
        "alignment.fa": ">A\nAAA\n>B\nAAG\n",
        "tree.nwk": "(A:1,B:1);",
        "alignment.fa.iqtree": "Model of substitution: MG\n",
        "alignment.fa.state": "# state\n",
    }.items():
        (source / ("PGK." + name)).write_text(content)
    out = tmp_path / "out"
    out.mkdir()
    iqtree = out / "csubst_iqtree"
    iqtree.mkdir()
    prefix = runtime.infer_iqtree_output_prefix(out / "alignment.fa.gz", iqtree, base_dir=out)
    return source, out, Path(prefix + ".state.csubst-manifest.json")


@pytest.mark.parametrize("kind", ["file", "directory", "symlink"])
@pytest.mark.parametrize("force", [False, True])
def test_dataset_preflights_generated_manifest(tmp_path, kind, force):
    source, out, manifest = _prepare_dataset_with_manifest(tmp_path)
    if kind == "file":
        manifest.write_text("previous")
    elif kind == "directory":
        manifest.mkdir()
    else:
        manifest.symlink_to(tmp_path / "missing")
    if kind == "file" and force:
        main_dataset._copy_dataset_files("PGK", source, out, force=force)
        assert isinstance(json.loads(manifest.read_text()), dict)
    else:
        with pytest.raises(FileExistsError):
            main_dataset._copy_dataset_files("PGK", source, out, force=force)
        assert not (out / "alignment.fa.gz").exists()
        assert not (out / "tree.nwk").exists()
        if kind == "file":
            assert manifest.read_text() == "previous"
        elif kind == "symlink":
            assert manifest.is_symlink()
        else:
            assert manifest.is_dir()


@pytest.mark.parametrize("target", ["tree.nwk", "alignment.fa.gz", "manifest"])
@pytest.mark.parametrize("force", [False, True])
def test_dataset_preflights_hard_links(tmp_path, capsys, target, force):
    source, out, manifest = _prepare_dataset_with_manifest(tmp_path)
    (source / "PGK.a.txt").write_text("first")
    destination = manifest if target == "manifest" else out / target
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_bytes(b"keep me")
    destination.hardlink_to(unrelated)

    message = "hard-linked" if force else "--force yes"
    with pytest.raises(FileExistsError, match=message) as exc:
        main_dataset._copy_dataset_files("PGK", source, out, force=force)

    assert destination.name in str(exc.value)
    assert unrelated.read_bytes() == b"keep me"
    assert destination.samefile(unrelated)
    assert [path for path in out.rglob("*") if path.is_file()] == [destination]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "file_name, destination, compress",
    [
        ("alignment.fa", "alignment.fa.gz", True),
        ("sequences.FASTA", "sequences.FASTA.gz", True),
        ("sequences.faa", "sequences.faa.gz", True),
        ("sequences.fna", "sequences.fna.gz", True),
        ("sequences.FA.GZ", "sequences.FA.GZ", False),
        ("alignment.fa.iqtree", "{iqtree_prefix}.iqtree", False),
        ("alignment.fa.log", "{iqtree_prefix}.log", False),
        ("alignment.fa.rate", "{iqtree_prefix}.rate", False),
        ("ALIGNMENT.FA.STATE", "{iqtree_prefix}.state", False),
        ("alignment.fa.treefile", "{iqtree_prefix}.treefile", False),
        ("other.state", "other.state", False),
        ("foreground.txt", "foreground.txt", False),
    ],
)
def test_copy_dataset_file_routing(tmp_path, capsys, file_name, destination, compress):
    dataset_dir = tmp_path / "dataset"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir()
    out_dir.mkdir()
    content = b">s1\nATG\n"
    if file_name.lower().endswith(".gz"):
        content = gzip.compress(content, mtime=0)
    (dataset_dir / ("PGK." + file_name)).write_bytes(content)

    main_dataset._copy_dataset_files("PGK", dataset_dir, out_dir)

    iqtree_prefix = runtime.infer_iqtree_output_prefix(
        alignment_file=str(out_dir / "alignment.fa.gz"),
        iqtree_outdir=str(out_dir / "csubst_iqtree"),
        base_dir=str(out_dir),
    )
    destination = destination.format(
        iqtree_prefix=main_dataset.os.path.relpath(iqtree_prefix, out_dir)
    )
    output = out_dir / destination
    assert sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*") if path.is_file()) == [destination]
    assert (gzip.decompress(output.read_bytes()) if compress else output.read_bytes()) == content
    assert capsys.readouterr().out == "Copying PGK file: {}\n".format(destination)


@pytest.mark.parametrize("existing_kind", ["file", "directory", "symlink"])
@pytest.mark.parametrize("force", [False, True])
def test_copy_dataset_preflights_all_destinations(tmp_path, capsys, existing_kind, force):
    dataset_dir = tmp_path / "dataset"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir()
    out_dir.mkdir()
    (dataset_dir / "PGK.a.txt").write_bytes(b"first")
    (dataset_dir / "PGK.z.txt").write_bytes(b"last")
    existing = out_dir / "z.txt"
    if existing_kind == "file":
        existing.write_bytes(b"previous")
    elif existing_kind == "directory":
        existing.mkdir()
    else:
        existing.symlink_to(tmp_path / "missing")

    if existing_kind == "file" and force:
        main_dataset._copy_dataset_files("PGK", dataset_dir, out_dir, force=force)
        assert (out_dir / "a.txt").read_bytes() == b"first"
        assert existing.read_bytes() == b"last"
        assert capsys.readouterr().out == "Copying PGK file: a.txt\nCopying PGK file: z.txt\n"
    else:
        message = "--force yes" if existing_kind == "file" else "not a regular file"
        with pytest.raises(FileExistsError, match=message):
            main_dataset._copy_dataset_files("PGK", dataset_dir, out_dir, force=force)
        assert not (out_dir / "a.txt").exists()
        assert not (out_dir / "csubst_iqtree").exists()
        assert capsys.readouterr().out == ""
        if existing_kind == "file":
            assert existing.read_bytes() == b"previous"
        elif existing_kind == "directory":
            assert existing.is_dir()
        else:
            assert existing.is_symlink()


@pytest.mark.parametrize("iqtree", ["extra.fa.gz", "extra.fa.gz/children", "alias/extra.fa.gz/children"])
@pytest.mark.parametrize("force", [False, True])
def test_dataset_copy_rejects_iqtree_directory_at_or_below_a_file(tmp_path, capsys, iqtree, force):
    (tmp_path / "PGK.a.txt").write_bytes(b"first")
    (tmp_path / "PGK.extra.fa").write_bytes(b">A\nAAA\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "alias").symlink_to(out, target_is_directory=True)

    with pytest.raises(ValueError, match="extra.fa.gz"):
        main_dataset._copy_dataset_files("PGK", tmp_path, out, iqtree_outdir=out / iqtree, force=force)

    assert list(out.iterdir()) == [out / "alias"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name, target", [("alignment.fa", "alignment.fa.gz"), ("tree.nwk", "tree.nwk")])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_dataset_failed_copy_preserves_destination(tmp_path, monkeypatch, name, target, force, error):
    (tmp_path / ("PGK." + name)).write_bytes(b"new content")
    out = tmp_path / "out"
    out.mkdir()
    destination = out / target
    if force:
        destination.write_bytes(b"previous")
    unrelated = out / ".csubst-unrelated.tmp"
    unrelated.write_bytes(b"keep")

    def fail_copy(src, dst):
        dst.write(src.read(3))
        raise error("interrupted copy")

    monkeypatch.setattr(shutil, "copyfileobj", fail_copy)
    with pytest.raises(error, match="interrupted copy"):
        main_dataset._copy_dataset_files("PGK", tmp_path, out, force=force)

    expected = {unrelated, out / "csubst_iqtree"}
    if force:
        assert destination.read_bytes() == b"previous"
        expected.add(destination)
    assert set(out.rglob("*")) == expected
    assert unrelated.read_bytes() == b"keep"


@pytest.mark.parametrize("kind, message", [
    ("file", "--force yes"),
    ("symlink", "not a regular file"),
    ("hardlink", "hard-linked"),
    ("log", "must not overwrite log"),
])
def test_dataset_rechecks_destination_after_copy(tmp_path, monkeypatch, kind, message):
    (tmp_path / "PGK.alignment.fa").write_bytes(b">A\nAAA\n")
    out = tmp_path / "out"
    out.mkdir()
    destination = out / "alignment.fa.gz"
    other = tmp_path / "other"
    other.write_bytes(b"keep")
    log = tmp_path / "run.log"
    copy = shutil.copyfileobj

    def create_conflict(src, dst):
        copy(src, dst)
        if kind == "file":
            destination.write_bytes(b"late")
        elif kind == "symlink":
            destination.symlink_to(other)
        elif kind == "hardlink":
            destination.hardlink_to(other)
        else:
            log.symlink_to(destination)

    monkeypatch.setattr(shutil, "copyfileobj", create_conflict)
    with output_safety.output_context([("log --log_file", log)]):
        with pytest.raises(ValueError if kind == "log" else FileExistsError, match=message):
            main_dataset._copy_dataset_files("PGK", tmp_path, out, force=kind != "file")

    assert other.read_bytes() == b"keep"
    assert not list(out.rglob("*.tmp"))
    if kind == "file":
        assert destination.read_bytes() == b"late"
    elif kind == "log":
        assert log.is_symlink() and not destination.exists()
    else:
        assert destination.samefile(other)
        assert destination.is_symlink() == (kind == "symlink")


def test_dataset_rechecks_manifest_and_keeps_completed_files(tmp_path, monkeypatch):
    source, out, manifest = _prepare_dataset_with_manifest(tmp_path)
    copy = shutil.copyfileobj

    def create_manifest(src, dst):
        copy(src, dst)
        if src.name.endswith("tree.nwk"):
            manifest.write_bytes(b"late")

    monkeypatch.setattr(shutil, "copyfileobj", create_manifest)
    with pytest.raises(FileExistsError, match="--force yes"):
        main_dataset._copy_dataset_files("PGK", source, out)
    assert manifest.read_bytes() == b"late"
    assert (out / "tree.nwk").read_bytes() == (source / "PGK.tree.nwk").read_bytes()
    assert not list(out.rglob("*.tmp"))


def test_dataset_copy_modes_without_hard_links(tmp_path, monkeypatch):
    def no_links(*args, **kwargs):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(os, "link", no_links)
    (tmp_path / "PGK.alignment.fa").write_bytes(b">A\nAAA\n")
    source = tmp_path / "PGK.tree.nwk"
    source.write_bytes(b"(A,B);")
    source.chmod(0o751)
    out = tmp_path / "out"
    out.mkdir()
    alignment = out / "alignment.fa.gz"
    tree = out / "tree.nwk"
    previous = os.umask(0o027)
    try:
        main_dataset._copy_dataset_files("PGK", tmp_path, out)
        assert stat.S_IMODE(alignment.stat().st_mode) == 0o640
        assert stat.S_IMODE(tree.stat().st_mode) == 0o751
        alignment.chmod(0o604)
        tree.chmod(0o600)
        main_dataset._copy_dataset_files("PGK", tmp_path, out, force=True)
        assert stat.S_IMODE(alignment.stat().st_mode) == 0o604
        assert stat.S_IMODE(tree.stat().st_mode) == 0o751
    finally:
        os.umask(previous)


@pytest.mark.parametrize("name, target", [
    ("alignment.fa", "alignment.fa.gz"),
    ("tree.nwk", "tree.nwk"),
    ("extra.state.csubst-manifest.json", "extra.state.csubst-manifest.json"),
])
@pytest.mark.parametrize("late", [False, True])
def test_dataset_force_respects_write_access(tmp_path, monkeypatch, name, target, late):
    (tmp_path / "PGK.a.txt").write_bytes(b"first")
    (tmp_path / ("PGK." + name)).write_bytes(b"new")
    out = tmp_path / "out"
    out.mkdir()
    destination = out / target
    destination.write_bytes(b"previous")
    destination.chmod(0o444)
    writable = os.access(destination, os.W_OK)
    if late:
        destination.chmod(0o644)
        copy = shutil.copyfileobj

        def revoke_write_access(src, dst):
            copy(src, dst)
            if src.name.endswith(name):
                destination.chmod(0o444)

        monkeypatch.setattr(shutil, "copyfileobj", revoke_write_access)

    if writable:  # Privileged processes can still write a 0444 file.
        main_dataset._copy_dataset_files("PGK", tmp_path, out, force=True)
        data = destination.read_bytes()
        assert (gzip.decompress(data) if target.endswith(".gz") else data) == b"new"
    else:
        with pytest.raises(PermissionError) as error:
            main_dataset._copy_dataset_files("PGK", tmp_path, out, force=True)
        assert error.value.filename == str(destination)
        assert destination.read_bytes() == b"previous"
        assert stat.S_IMODE(destination.stat().st_mode) == 0o444
        assert (out / "a.txt").exists() == late
    assert not list(out.rglob("*.tmp"))


def test_dataset_force_replaces_read_only_generated_manifest(tmp_path):
    source, out, manifest = _prepare_dataset_with_manifest(tmp_path)
    manifest.write_text("previous")
    manifest.chmod(0o444)
    main_dataset._copy_dataset_files("PGK", source, out, force=True)
    assert isinstance(json.loads(manifest.read_text()), dict)


def test_dataset_gzip_is_reproducible_with_original_filename(tmp_path):
    content = b">A\nAAA\n"
    (tmp_path / "PGK.alignment.fa").write_bytes(content)
    out = tmp_path / "out"
    out.mkdir()
    destination = out / "alignment.fa.gz"
    main_dataset._copy_dataset_files("PGK", tmp_path, out)
    first = destination.read_bytes()
    main_dataset._copy_dataset_files("PGK", tmp_path, out, force=True)
    assert destination.read_bytes() == first
    assert first[4:8] == bytes(4)
    assert first[3] & 0x08 and first[10:].startswith(b"alignment.fa\x00")
    assert gzip.decompress(first) == content


def test_copy_dataset_files_writes_fasta_as_gz(tmp_path):
    dataset_dir = tmp_path / "dataset"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir()
    out_dir.mkdir()
    (dataset_dir / "PEPC.alignment.fa").write_text(">s1\nAAAA\n>s2\nAAAT\n", encoding="utf-8")
    (dataset_dir / "PEPC.untrimmed_cds.fa").write_text(">s1\nATGATG\n>s2\nATGATA\n", encoding="utf-8")
    (dataset_dir / "PEPC.tree.nwk").write_text("(s1:1,s2:1);\n", encoding="utf-8")
    (dataset_dir / "PEPC.foreground.txt").write_text("lineage\ts1\n", encoding="utf-8")
    (dataset_dir / "PEPC.alignment.fa.state").write_text("# state\n", encoding="utf-8")
    (dataset_dir / "PEPC.alignment.fa.treefile").write_text("(s1:1,s2:1);\n", encoding="utf-8")
    (dataset_dir / "PEPC.alignment.fa.iqtree").write_text(
        "Model of substitution: MG\n", encoding="utf-8"
    )
    # Different dataset prefix should be ignored.
    (dataset_dir / "PEPC2.alignment.fa").write_text(">x\nAAAA\n", encoding="utf-8")

    main_dataset._copy_dataset_files(name="PEPC", dir_dataset=str(dataset_dir), output_dir=str(out_dir))

    assert (out_dir / "alignment.fa.gz").exists() is True
    assert (out_dir / "untrimmed_cds.fa.gz").exists() is True
    assert (out_dir / "tree.nwk").exists() is True
    assert (out_dir / "foreground.txt").exists() is True
    iqtree_prefix = runtime.infer_iqtree_output_prefix(
        alignment_file=str(out_dir / "alignment.fa.gz"),
        iqtree_outdir=str(out_dir / "csubst_iqtree"),
        base_dir=str(out_dir),
    )
    assert (out_dir / "csubst_iqtree").exists() is True
    assert main_dataset.os.path.isfile(iqtree_prefix + ".state") is True
    assert main_dataset.os.path.isfile(iqtree_prefix + ".treefile") is True
    assert main_dataset.os.path.isfile(iqtree_prefix + ".state.csubst-manifest.json") is True
    assert (out_dir / "alignment.fa.state").exists() is False
    assert (out_dir / "PEPC2.alignment.fa.gz").exists() is False

    with gzip.open(out_dir / "alignment.fa.gz", mode="rt", encoding="utf-8") as f:
        assert f.read() == ">s1\nAAAA\n>s2\nAAAT\n"
    with gzip.open(out_dir / "untrimmed_cds.fa.gz", mode="rt", encoding="utf-8") as f:
        assert f.read() == ">s1\nATGATG\n>s2\nATGATA\n"
    assert (out_dir / "tree.nwk").read_text(encoding="utf-8") == "(s1:1,s2:1);\n"

    with pytest.raises(FileExistsError, match="--force"):
        main_dataset._copy_dataset_files(
            name="PEPC",
            dir_dataset=str(dataset_dir),
            output_dir=str(out_dir),
        )
    main_dataset._copy_dataset_files(
        name="PEPC",
        dir_dataset=str(dataset_dir),
        output_dir=str(out_dir),
        force=True,
    )
