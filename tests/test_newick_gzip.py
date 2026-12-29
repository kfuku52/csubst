"""Newick compression across the CLI, tree helpers and ETE backends."""

import gzip
import json
import os
from pathlib import Path
import stat
from unittest.mock import Mock
import zlib

import pytest

from cli_runner import run_csubst
from csubst import ete, output_safety, parser_misc, tree


def test_gzip_rooted_tree_and_explicit_iqtree_use_literal_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    newick = "((A:1,B:1)001:1,γ:1)Root;"
    Path(newick).write_text("(wrong,tree);", encoding="utf-8")
    source = tmp_path / "data"
    source.write_bytes(gzip.compress(newick.encode()))
    link = tmp_path / "tree.nwk.GZ"
    link.symlink_to(source)
    g = tree.read_treefile({"rooted_tree_file": link})
    assert g["num_node"] == 5
    assert g["rooted_tree"].name == "Root"
    assert ete.get_leaf_names(ete.PhyloNode(link)) == ["A", "B", "γ"]

    fitted = tmp_path / "fit.treefile.gz"
    fitted.write_bytes(gzip.compress("(A:1,B:2,γ:6)Node1;".encode()))
    g["iqtree_treefile"] = str(fitted)
    result = parser_misc.annotate_tree(g)["tree"]
    assert ete.get_common_ancestor(result, ["A", "B"]).name == "Node1"
    assert [child.dist for child in ete.get_children(result)] == [3, 3]


@pytest.mark.parametrize("damage, cause", [
    ("missing_header", gzip.BadGzipFile), ("plain", gzip.BadGzipFile),
    ("deflate", zlib.error), ("truncated", EOFError), ("crc", gzip.BadGzipFile),
])
def test_corrupt_gzip_reports_option_path_and_cause(tmp_path, damage, cause):
    path = tmp_path / "fit.treefile.gz"
    payload = b"(A:1,B:1);"
    data = bytearray(gzip.compress(payload))
    if damage == "missing_header":
        data.clear()
    elif damage == "plain":
        data = payload
    elif damage == "deflate":
        data[10] |= 0x06  # Reserved DEFLATE block type.
    elif damage == "truncated":
        del data[-1:]
    else:
        data[-8] ^= 1
    path.write_bytes(data)
    g = {"iqtree_treefile": path, "rooted_tree": ete.PhyloNode("(A:1,B:1);")}
    with pytest.raises(ValueError, match="--iqtree_treefile") as error:
        parser_misc.annotate_tree(g, ignore_tree_inconsistency=True)
    assert str(path) in str(error.value) and "gzip" in str(error.value).lower()
    assert isinstance(error.value.__cause__, cause)


@pytest.mark.parametrize("payload, cause", [
    (b"", ete.NewickError), (b"(A:bad,B:1);", ete.NewickError),
    (b"(A:1,\xff:1);", UnicodeDecodeError),
])
def test_gzip_still_validates_newick_and_utf8(tmp_path, payload, cause):
    path = tmp_path / "tree.gz"
    path.write_bytes(gzip.compress(payload))
    with pytest.raises(ValueError, match="--rooted_tree_file") as error:
        tree.read_rooted_newick(path)
    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, cause)


def test_gzip_still_requires_a_root(tmp_path):
    path = tmp_path / "tree.gz"
    path.write_bytes(gzip.compress(b"(A,B,C);"))
    with pytest.raises(AssertionError, match="may be unrooted"):
        tree.read_treefile({"rooted_tree_file": path})


def test_gzip_rejects_fifo_before_open(tmp_path, monkeypatch):
    path = tmp_path / "pipe.gz"
    os.mkfifo(path)
    monkeypatch.setattr("builtins.open", lambda *a, **kw: pytest.fail("opened FIFO"))
    with pytest.raises(ValueError, match="not a regular file"):
        tree.read_rooted_newick(path)


@pytest.mark.parametrize("backend", ["ete3", "ete4"])
def test_gzip_probe_miss_never_passes_path_to_backend(tmp_path, monkeypatch, backend):
    path = tmp_path / "tree.GZ"
    os.mkfifo(path)
    monkeypatch.setattr(os.path, "exists", lambda name: False)
    monkeypatch.setattr(ete, "_backend", backend)
    backend_module = Mock()
    monkeypatch.setattr(ete, "_ete_mod", backend_module)
    with pytest.raises(ValueError, match="Newick file.*not a regular file"):
        ete.PhyloNode(str(path))
    assert not backend_module.mock_calls


@pytest.mark.parametrize("swap_before_open", [True, False])
def test_gzip_uses_checked_descriptor(tmp_path, monkeypatch, swap_before_open):
    path = tmp_path / "tree.gz"
    path.write_bytes(gzip.compress(b"(A,B);"))
    replacement = tmp_path / "replacement"
    replacement.write_bytes(gzip.compress(b"(wrong,tree);"))
    original_open = os.open

    def swap(filename, flags):
        assert flags & os.O_NONBLOCK
        if swap_before_open:
            replacement.replace(path)
        fd = original_open(filename, flags)
        if not swap_before_open:
            replacement.replace(path)
        return fd

    monkeypatch.setattr(os, "open", swap)
    if swap_before_open:
        with pytest.raises(ValueError, match="file changed while opening"):
            tree.read_rooted_newick(path)
    else:
        assert ete.get_leaf_names(tree.read_rooted_newick(path)) == ["A", "B"]


def test_write_gzip_tree_round_trip_and_numerical_labels(tmp_path):
    tr = tree.add_numerical_node_labels(ete.PhyloNode("(A:1,β:2)R;"))
    path = tmp_path / "tree.nwk.GZ"
    expected = ete.write_tree(tr)
    assert ete.write_tree(tr, outfile=path) is None
    assert gzip.decompress(path.read_bytes()).decode() == expected
    assert ete.get_leaf_names(tree.read_rooted_newick(path)) == ["A", "β"]
    tree.write_tree(tr, outfile=str(path))
    assert ete.get_leaf_names(tree.read_rooted_newick(path)) == ["A|0", "β|1"]
    assert ete.get_leaf_names(tr) == ["A", "β"]


@pytest.mark.parametrize("as_path", [str, os.fsencode])
def test_gzip_writer_protects_input_aliases(tmp_path, as_path):
    source = tmp_path / "input.gz"
    source.write_bytes(gzip.compress(b"(A,B);"))
    alias = tmp_path / "output.gz"
    alias.hardlink_to(source)
    original = source.read_bytes()
    with output_safety.output_context([("input tree", source)]):
        with pytest.raises(ValueError, match="must not overwrite input tree"):
            ete.write_tree(ete.PhyloNode("(C,D);"), outfile=as_path(alias))
    assert source.read_bytes() == original


both_formats = pytest.mark.parametrize("filename", ["tree.nwk", "tree.nwk.gz"])


@both_formats
@pytest.mark.parametrize("restore_path", [False, True])
def test_writer_checks_alias_at_final_validation(tmp_path, monkeypatch, filename, restore_path):
    source = tmp_path / "input.nwk"
    original = b"(A,B);"
    source.write_bytes(original)
    output = tmp_path / filename
    saved = tmp_path / "saved"
    if restore_path:
        output.write_bytes(b"previous output")
    original_open, original_stat = os.open, os.stat
    staged = False

    def open_stage(path, flags, *args, **kwargs):
        nonlocal staged
        if Path(path) == output:
            assert flags & os.O_NONBLOCK and not flags & (os.O_CREAT | os.O_TRUNC)
            return original_open(path, flags, *args, **kwargs)
        assert Path(path).parent == output.parent and Path(path) != output
        assert flags & os.O_EXCL
        staged = True
        return original_open(path, flags, *args, **kwargs)

    def swap(path, *args, **kwargs):
        if not staged or path != str(output):
            return original_stat(path, *args, **kwargs)
        if restore_path:
            output.rename(saved)
        output.hardlink_to(source)
        info = original_stat(path, *args, **kwargs)
        if restore_path:
            saved.replace(output)
        return info

    tr = ete.PhyloNode("(C,D);")
    monkeypatch.setattr(os, "open", open_stage)
    monkeypatch.setattr(os, "stat", swap)
    with output_safety.output_context([("input tree", source)]):
        with pytest.raises(ValueError, match="must not overwrite input tree"):
            ete.write_tree(tr, outfile=output)
    assert source.read_bytes() == original
    if restore_path:
        assert output.read_bytes() == b"previous output"


@both_formats
@pytest.mark.parametrize("replace_source", [False, True])
def test_writer_protects_renamed_input(tmp_path, monkeypatch, filename, replace_source):
    source = tmp_path / "input.nwk"
    original = b"(A,B);"
    source.write_bytes(original)
    identity = source.stat()
    output = tmp_path / filename
    original_open = os.open

    def swap(path, flags, *args, **kwargs):
        source.rename(output)
        if replace_source:
            source.write_bytes(b"(E,F);")
        return original_open(path, flags, *args, **kwargs)

    tr = ete.PhyloNode("(C,D);")
    monkeypatch.setattr(os, "open", swap)
    with output_safety.output_context([("input tree", source)]):
        with pytest.raises(ValueError, match="must not overwrite input tree"):
            ete.write_tree(tr, outfile=output)
    assert os.path.samestat(identity, output.stat())
    assert output.read_bytes() == original


@pytest.mark.parametrize("suffix", ["tree.nwk", "tree.nwk.gz"])
@pytest.mark.parametrize("swap", ["during_write", "before_write", "replacement", "moved_replacement"])
def test_writer_protects_input_from_initial_validation(tmp_path, suffix, swap):
    from csubst import runtime

    source = tmp_path / "input.nwk"
    original = b"(A,B);"
    source.write_bytes(original)
    alias = tmp_path / "original"
    alias.hardlink_to(source)
    replacement = b"(E,F);"
    with output_safety.output_context([("input tree", source)]):
        if swap == "moved_replacement":
            source.unlink()
            source.write_bytes(replacement)
        output = Path(runtime.output_path({"outdir": str(tmp_path)}, suffix))
        output.write_bytes(b"previous output")
        if swap == "before_write":
            source.replace(output)
            source.write_bytes(replacement)

        def serialize(**kwargs):
            if swap in ("during_write", "moved_replacement"):
                source.replace(output)
            elif swap == "replacement":
                output.replace(source)
                source.write_bytes(replacement)
                output.hardlink_to(source)
            return "(C,D);"

        with pytest.raises(ValueError, match="must not overwrite input tree"):
            ete.write_tree(Mock(write=serialize), outfile=output)
    assert alias.read_bytes() == original
    assert output.read_bytes() == (replacement if swap in ("replacement", "moved_replacement") else original)
    if swap in ("before_write", "replacement"):
        assert source.read_bytes() == replacement


@both_formats
def test_protected_file_created_after_entry_moves_during_deepcopy(tmp_path, filename):
    from csubst import runtime

    source = tmp_path / "inferred.state"
    with output_safety.output_context([("input state", source)]):
        source.write_bytes(b"protected")
        output = Path(runtime.output_path({"outdir": str(tmp_path)}, filename))
        output.write_bytes(b"old tree")

        class MovingTree:
            def __deepcopy__(self, memo):
                source.replace(output)
                return tree.add_numerical_node_labels(ete.PhyloNode("(A,B);"))

        with pytest.raises(ValueError, match="must not overwrite input state"):
            tree.write_tree(MovingTree(), outfile=output)
        assert output.read_bytes() == b"protected"


def test_writer_rejects_open_fifo(tmp_path):
    path = tmp_path / "tree.nwk.gz"
    os.mkfifo(path)
    # With a reader present, a nonblocking write-only open succeeds.
    reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(ValueError, match="not a regular file"):
            ete.write_tree(ete.PhyloNode("(A,B);"), outfile=path)
        assert os.read(reader, 1) == b""
    finally:
        os.close(reader)


@both_formats
@pytest.mark.parametrize("failure", ["write", "close"])
def test_newick_failure_preserves_previous_destination(tmp_path, monkeypatch, filename, failure):
    from contextlib import contextmanager

    output = tmp_path / filename
    output.write_bytes(b"previous output")
    fdopen = os.fdopen

    @contextmanager
    def faulty_stream(*args, **kwargs):
        with fdopen(*args, **kwargs) as stream:
            if failure == "write":
                def fail(data):
                    stream.write(data[:2])
                    raise OSError("write failed")

                wrapped = Mock(wraps=stream)
                wrapped.write = fail
                yield wrapped
            else:
                yield stream
        raise OSError("close failed")

    monkeypatch.setattr(os, "fdopen", faulty_stream)
    with pytest.raises(OSError, match=failure + " failed"):
        ete.write_tree(ete.PhyloNode("(A,B);"), outfile=output)
    assert output.read_bytes() == b"previous output"
    assert list(tmp_path.iterdir()) == [output]


@both_formats
def test_newick_success_detaches_existing_hardlink(tmp_path, filename):
    output = tmp_path / filename
    output.write_bytes(b"previous output")
    other = tmp_path / "other"
    other.hardlink_to(output)
    ete.write_tree(ete.PhyloNode("(A,B);"), outfile=output)
    assert other.read_bytes() == b"previous output"
    assert ete.get_leaf_names(tree.read_rooted_newick(output)) == ["A", "B"]


def test_output_symlink_keeps_requested_compression_and_protection(tmp_path):
    target = tmp_path / "tree"
    target.write_bytes(b"previous")
    link = tmp_path / "result.gz"
    link.symlink_to(target)
    tr = ete.PhyloNode("(A,B);")
    with output_safety.output_context([("log --log_file", target)]):
        with pytest.raises(ValueError, match="must not overwrite log --log_file"):
            ete.write_tree(tr, outfile=link)
    assert target.read_bytes() == b"previous"
    ete.write_tree(tr, outfile=link)
    assert link.is_symlink()
    assert gzip.decompress(target.read_bytes()).decode() == ete.write_tree(tr)


@both_formats
@pytest.mark.parametrize("fifo", [False, True])
def test_unresolved_output_link(tmp_path, filename, fifo):
    link, victim = tmp_path / filename, tmp_path / "victim"
    link.symlink_to("missing/../victim")
    if fifo:
        os.mkfifo(victim)
    else:
        victim.write_bytes(b"keep")
    tr = Mock()
    tr.write.return_value = "(A,B);"
    with pytest.raises(FileNotFoundError):
        ete.write_tree(tr, outfile=link)
    tr.write.assert_not_called()
    assert os.readlink(link) == "missing/../victim"
    assert victim.is_fifo() if fifo else victim.read_bytes() == b"keep"


@both_formats
@pytest.mark.parametrize("change", ["new", "swap", "copy"])
def test_writer_preserves_changed_target(tmp_path, filename, change):
    path = tmp_path / filename
    if change != "new":
        path.write_bytes(b"keep")

    def mutate(**kwargs):
        other = tmp_path / "other"
        other.write_bytes(b"unrelated")
        other.replace(path)
        return "(A,B);"

    class MovingTree:
        def __deepcopy__(self, memo):
            return ete.PhyloNode(mutate())

    with pytest.raises(ValueError, match="output changed"):
        if change == "copy":
            tree.write_tree(MovingTree(), outfile=path, add_numerical_label=False)
        else:
            ete.write_tree(Mock(write=mutate), outfile=path)
    assert path.read_bytes() == b"unrelated"
    assert list(tmp_path.iterdir()) == [path]


@both_formats
@pytest.mark.parametrize("late", [False, True])
def test_writer_requires_write_access(tmp_path, monkeypatch, filename, late):
    path = tmp_path / filename
    path.write_bytes(b"keep")
    path.chmod(0o444)
    writable = os.access(path, os.W_OK)
    if late:
        path.chmod(0o644)
        sync = os.fsync

        def revoke(fd):
            sync(fd)
            path.chmod(0o444)

        monkeypatch.setattr(os, "fsync", revoke)
    tr = ete.PhyloNode("(A,B);")
    if writable:  # Privileged user
        ete.write_tree(tr, outfile=path)
        assert ete.get_leaf_names(tree.read_rooted_newick(path)) == ["A", "B"]
    else:
        with pytest.raises(PermissionError):
            ete.write_tree(tr, outfile=path)
        assert path.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [path]


@both_formats
def test_writer_rechecks_type_before_replacement(tmp_path, filename):
    output = tmp_path / filename

    def serialize(**kwargs):
        os.mkfifo(output)
        return "(A,B);"

    with pytest.raises(ValueError, match="not a regular file"):
        ete.write_tree(Mock(write=serialize), outfile=output)
    assert output.is_fifo() and list(tmp_path.iterdir()) == [output]


@both_formats
def test_writer_respects_umask_and_preserves_existing_permissions(tmp_path, filename):
    output = tmp_path / filename
    tr = ete.PhyloNode("(A,B);")
    previous = os.umask(0o027)
    try:
        ete.write_tree(tr, outfile=output)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(output.stat().st_mode) == 0o640

    output.chmod(0o600)
    with output.open("ab") as handle:
        handle.write(b"trailing garbage")
    ete.write_tree(tr, outfile=output)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    data = output.read_bytes()
    if filename.endswith(".gz"):
        data = gzip.decompress(data)
    assert data == ete.write_tree(tr).encode()


@pytest.mark.parametrize("backend", ["ete3", "ete4"])
def test_ete_serialization_is_identical_for_text_plain_and_gzip(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(ete, "_backend", backend)
    tr = Mock()
    tr.write.return_value = "(A:1,β:2);"
    text = ete.write_tree(tr, format=5)
    plain, zipped = tmp_path / "tree.nwk", tmp_path / "tree.nwk.gz"
    assert ete.write_tree(tr, format=5, outfile=plain) is None
    assert ete.write_tree(tr, format=5, outfile=zipped) is None
    assert gzip.decompress(zipped.read_bytes()) == plain.read_bytes() == text.encode()
    assert tr.write.call_count == 3
    for call in tr.write.call_args_list:
        assert call.kwargs.get("outfile") is None
        if backend == "ete3":
            assert call.kwargs["format"] == 5
        else:
            assert call.kwargs == {"parser": 5, "format_root_node": True}


@pytest.mark.cli
@pytest.mark.parametrize("truncated", [False, True])
def test_doctor_gzip_tree_diagnostics(tmp_path, truncated):
    (tmp_path / "input.fa").write_text(">A\nATG\n>B\nGCA\n")
    data = gzip.compress(b"(A:1,B:1);")
    (tmp_path / "input.nwk.gz").write_bytes(data[:-1] if truncated else data)
    result = run_csubst(["doctor", "--alignment_file", "input.fa", "--rooted_tree_file", "input.nwk.gz",
                         "--check_iqtree_exe", "no"], tmp_path)
    assert result.returncode == (2 if truncated else 0), result.stderr
    assert "Traceback" not in result.stderr
    report = json.loads((tmp_path / "csubst_doctor/csubst_doctor_summary.json").read_text())
    rows = {row["check_name"]: row for row in report["rows"]}
    assert rows["tree_path"]["status"] == "pass"
    if truncated:
        assert rows["tree_parse"]["status"] == "fail"
        message = rows["tree_parse"]["message"]
        assert all(token in message for token in ("--rooted_tree_file", "input.nwk.gz", "gzip"))
    else:
        assert rows["tree_rooted"]["status"] == rows["tree_leaf_names"]["status"] == "pass"


@pytest.mark.integration
def test_gzip_trait_tree_keeps_time_validation(tmp_path):
    from csubst import foreground
    from scan_fixtures import make_scan_context

    newick = "(((A:1,B:1)AB:1,(C:1,D:1)CD:1)X:1,((E:1,F:1)EF:1,(G:1,H:1)GH:1)Y:1)R;"
    g, _ = make_scan_context(newick, event_branches=("AB", "E"))
    states = tmp_path / "traits.tsv"
    states.write_text("name\ttrait\nA\t1\nB\t1\nE\t1\n")
    path = tmp_path / "time.nwk.gz"
    g.update(foreground=str(states), fg_format=2, fg_trait_tree=str(path))
    path.write_bytes(gzip.compress(newick.encode()))
    foreground.get_foreground_branch(g, write=False)
    assert g["_fg_trait_model"].positive_tips == 3
    path.write_bytes(gzip.compress(newick.replace("A:1", "A:2").encode()))
    with pytest.raises(ValueError, match="--fg_trait_tree requires an ultrametric"):
        foreground.get_foreground_branch(g, write=False)
