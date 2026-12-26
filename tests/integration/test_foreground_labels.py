
import gzip
import io

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from csubst import foreground
from csubst import ete, tree


def test_trait_labels_are_preserved_with_distinct_safe_output_names(tmp_path):
    labels = ['C4/CAM', 'C4%2FCAM', 'C4_PLACEHOLDER', '../outside']
    path = tmp_path / 'foreground.tsv'
    path.write_text('name\t' + '\t'.join(labels) + '\nA\t1\t1\t1\t1\nB\t2\t2\t2\t2\n')
    tr = tree.add_numerical_node_labels(ete.PhyloNode('(A:0.1,B:0.1);', format=1))
    g = dict(foreground=str(path), fg_format=2, tree=tr, fg_stem_only=True,
             outdir=str(tmp_path), output_prefix='csubst')
    result = foreground.get_foreground_branch(g)
    assert result['fg_df'].columns.tolist() == ['name'] + labels
    expected = ['C4%2FCAM', 'C4%252FCAM', 'C4_PLACEHOLDER', '..%2Foutside']
    for name in expected:
        assert (tmp_path / ('csubst_foreground_branch_' + name + '.txt')).is_file()
    plots = tree.plot_branch_category(g, str(tmp_path / 'branch'))
    assert {str(tmp_path / ('branch_' + name + '.pdf')) for name in expected} == set(plots)
    assert all(Path(path).stat().st_size > 0 for path in plots)


@pytest.mark.parametrize("fg_format", [1, 2])
@pytest.mark.parametrize("pattern, tip, other, background", [
    ("001", "001", "1", "0"),
    ("1e3", "1e3", "1000", ""),
    ("NA", "NA", "null", "NA"),
    ("null", "null", "NA", "null"),
    ("True", "True", "False", "0"),
    (r"tip\d", "tip1", "tip10", "0"),
])
def test_foreground_file_preserves_name_patterns(tmp_path, fg_format, pattern, tip, other, background):
    path = tmp_path / "foreground.tsv"
    if fg_format == 1:
        contents = f"7\t{pattern}\n{background}\t{other}\n"
        trait = "PLACEHOLDER"
    else:
        contents = f"taxon\ttrait\n{pattern}\t7\n{other}\t{background}\n"
        trait = "trait"
    path.write_text(contents, encoding="utf-8")
    tr = tree.add_numerical_node_labels(ete.PhyloNode(f"({tip}:1,{other}:1);", format=1))
    g = dict(foreground=str(path), fg_format=fg_format, tree=tr, fg_stem_only=True)

    result = foreground.get_foreground_branch(g, write=False)

    assert result["fg_df"]["name"].tolist() == [pattern, other]
    lineages = [7, 0] if background == "0" else [7, np.nan]
    pd.testing.assert_series_equal(result["fg_df"][trait], pd.Series(lineages, name=trait))
    assert result["fg_leaf_names"][trait] == [[tip]]
    labels = {node.name: ete.get_prop(node, "numerical_label") for node in ete.get_leaves(tr)}
    assert result["fg_ids"][trait].tolist() == [labels[tip]]


@pytest.mark.parametrize("rows, expected", [
    ("A|B\tL1\n", [["B", "A"]]),
    ("(?i)a\tL1\n", [["A"]]),
    ("A\tL1\n[AB]\tL1\nB\tL2\n", [["B", "A"], ["B"]]),
])
def test_foreground_matches_whole_leaves_once_per_lineage(tmp_path, rows, expected):
    path = tmp_path / "foreground.tsv"
    path.write_text("name\ttrait\n" + rows + "[\t0\n", encoding="utf-8")
    tr = tree.add_numerical_node_labels(ete.PhyloNode("((B:1,AB:1):1,(A:1,BA:1):1);", format=1))
    g = dict(foreground=str(path), fg_format=2, tree=tr, fg_stem_only=True)

    result = foreground.get_foreground_branch(g, write=False)

    assert result["fg_leaf_names"]["trait"] == expected
    labels = {node.name: ete.get_prop(node, "numerical_label") for node in ete.get_leaves(tr)}
    assert result["fg_ids"]["trait"].tolist() == sorted({labels[name] for group in expected for name in group})


def test_foreground_reports_invalid_regex_even_after_match_all(tmp_path):
    path = tmp_path / "foreground.tsv"
    path.write_text("name\ttraitA\n.*\tL1\n[\tL1\n", encoding="utf-8")
    tr = tree.add_numerical_node_labels(ete.PhyloNode("(A:1,B:1);", format=1))
    g = dict(foreground=str(path), fg_format=2, tree=tr, fg_stem_only=True)

    with pytest.raises(ValueError) as exc:
        foreground.get_foreground_branch(g, write=False)

    message = str(exc.value)
    assert "foreground" in message and "traitA" in message and "L1" in message
    assert "[" in message and "unterminated character set" in message


def test_foreground_reports_duplicate_tree_leaves(capsys):
    g = {
        "tree": ete.PhyloNode("((A:1,A:1):1,B:1);", format=1),
        "fg_df": pd.DataFrame({"name": ["[AB]", "A"], "trait": [1, 1]}),
    }
    assert foreground.get_fg_leaf_names([1], "trait", g) == [["B"]]
    assert "The foreground leaf name cannot be identified: A ['A', 'A']" in capsys.readouterr().out


@pytest.mark.parametrize("fg_format, contents", [(1, "1\t\n"), (2, "name\ttrait\n\t1\n")])
def test_read_foreground_file_rejects_empty_sequence_name(tmp_path, fg_format, contents):
    path = tmp_path / "foreground.tsv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="sequence name"):
        foreground.read_foreground_file({"foreground": str(path), "fg_format": fg_format})


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("fg_format, contents", [
    (1, "1\tA\0B\n"),
    (1, "0\0x\tA\n"),
    (2, "taxon\ttrait\nA\0B\t1\n"),
    (2, "taxon\ttrait\nA\t0\0x\n"),
    (2, 'taxon\t"trait\0B"\nA\t1\n'),
])
def test_read_foreground_file_rejects_nul(tmp_path, fg_format, contents, compressed):
    path = tmp_path / ("foreground.tsv.gz" if compressed else "foreground.tsv")
    data = contents.encode()
    path.write_bytes(gzip.compress(data) if compressed else data)
    with pytest.raises(ValueError) as exc:
        foreground.read_foreground_file({"foreground": path, "fg_format": fg_format})
    message = str(exc.value)
    assert "--foreground" in message and str(path) in message and "NUL" in message
    assert "\0" not in message


@pytest.mark.parametrize("fg_format", [1, 2])
@pytest.mark.parametrize("data", [
    b"",
    b"not gzip",
    gzip.compress(b"")[:10] + b"\x07",  # Reserved DEFLATE block type after a valid gzip header.
    gzip.compress(b"name\ttrait\nA\t1\n")[:-4],
], ids=["empty", "bad-header", "bad-deflate", "truncated"])
def test_read_foreground_file_reports_invalid_gzip(tmp_path, fg_format, data):
    path = tmp_path / "foreground.tsv.gz"
    path.write_bytes(data)
    with pytest.raises(ValueError) as exc:
        foreground.read_foreground_file({"foreground": str(path), "fg_format": fg_format})
    message = str(exc.value)
    assert "--foreground" in message and str(path) in message and "gzip" in message.lower()


@pytest.mark.parametrize("fg_format", [1, 2])
def test_read_foreground_file_leaves_truncated_gzip_stream_open(fg_format):
    data = gzip.compress(b"name\ttrait\nA\t1\n")[:-4]
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as stream:
        with pytest.raises(ValueError) as exc:
            foreground.read_foreground_file({"foreground": stream, "fg_format": fg_format})
        assert "--foreground" in str(exc.value) and "gzip" in str(exc.value).lower()
        assert not stream.closed


@pytest.mark.parametrize("fg_format, contents", [
    (1, '7\t"A\\0B\t#1"\nNA\t001\n'),
    (2, 'taxon\ttrait\n"A\\0B\t#1"\t7\n001\tNA\n'),
])
@pytest.mark.parametrize("binary", [False, True], ids=["text", "bytes"])
def test_read_foreground_file_preserves_literal_backslash_zero(fg_format, contents, binary):
    prefix = "ignored\0prefix\n"
    text = prefix + "# comment\n\n" + contents
    stream = io.BytesIO(text.encode()) if binary else io.StringIO(text)
    stream.seek(len(prefix))
    result = foreground.read_foreground_file({"foreground": stream, "fg_format": fg_format})
    assert not stream.closed
    trait = "PLACEHOLDER" if fg_format == 1 else "trait"
    expected = pd.DataFrame({"name": ["A\\0B\t#1", "001"], trait: [7, np.nan]})
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("fg_format, first, last", [
    (1, "1\tA\n", "1\tB\0C\n"),
    (2, "taxon\ttrait\nA\t1\n", "B\0C\t1\n"),
])
@pytest.mark.parametrize("kind", ["text", "bytes", "gzip"])
def test_read_foreground_file_rejects_late_nul(tmp_path, fg_format, first, last, kind):
    # Put the NUL past the header reader's initial buffer.
    text = first + "# comment\n" * 30000 + last
    if kind == "gzip":
        source = tmp_path / "late.tsv.gz"
        source.write_bytes(gzip.compress(text.encode()))
    else:
        source = io.BytesIO(text.encode()) if kind == "bytes" else io.StringIO(text)
    with pytest.raises(ValueError, match="--foreground.*NUL"):
        foreground.read_foreground_file({"foreground": source, "fg_format": fg_format})
    if kind != "gzip":
        assert not source.closed


def test_read_foreground_file_rejects_invalid_fg_format1_shape(tmp_path):
    foreground_file = tmp_path / "foreground.tsv"
    foreground_file.write_text("1\tA\tEXTRA\n", encoding="utf-8")
    g = {"foreground": str(foreground_file), "fg_format": 1}
    with pytest.raises(ValueError, match="--fg_format 1"):
        foreground.read_foreground_file(g)


def test_read_foreground_file_rejects_invalid_fg_format2_shape(tmp_path):
    foreground_file = tmp_path / "foreground.tsv"
    foreground_file.write_text("name\nA\n", encoding="utf-8")
    g = {"foreground": str(foreground_file), "fg_format": 2}
    with pytest.raises(ValueError, match="--fg_format 2"):
        foreground.read_foreground_file(g)


@pytest.mark.parametrize("header, reason", [
    ("taxon\tname", "reserved"),
    ('name\t"name"', "reserved"),
    ('taxon\tx\t"x"', "duplicate"),
    ("taxon\t", "blank"),
    ('taxon\t"  "\tx', "blank"),
])
def test_read_foreground_file_rejects_ambiguous_trait_headers(tmp_path, header, reason):
    path = tmp_path / "foreground.tsv"
    path.write_text("# comment\n\n" + header + "\nA" + "\t1" * header.count("\t") + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        foreground.read_foreground_file({"foreground": str(path), "fg_format": 2})
    message = str(exc.value)
    assert "--foreground" in message and "--fg_format 2" in message
    assert reason in message.lower()


def test_read_foreground_file_preserves_literal_trait_headers(tmp_path):
    path = tmp_path / "foreground.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write('# comment\n\ntaxon\tNA\tNaN\t001\tx\tx.1\tName\t"形質\t#1"\n'
                     '001\t7\tNA\t1\t2\t3\t4\t5\n')
    result = foreground.read_foreground_file({"foreground": str(path), "fg_format": 2})
    assert result.columns.tolist() == ["name", "NA", "NaN", "001", "x", "x.1", "Name", "形質\t#1"]
    assert result.at[0, "name"] == "001"
    assert result.at[0, "NA"] == 7
    assert pd.isna(result.at[0, "NaN"])


@pytest.mark.parametrize("binary", [False, True], ids=["text", "bytes"])
def test_read_foreground_file_uses_current_stream_position(binary):
    prefix = "ignore\tname\n"
    contents = prefix + '# comment\n\ntaxon\tNA\t"形質\t#1"\n001\t7\tNA\nNA\t2\t1\n'
    stream = io.BytesIO(contents.encode()) if binary else io.StringIO(contents)
    stream.seek(len(prefix))
    result = foreground.read_foreground_file({"foreground": stream, "fg_format": 2})
    assert not stream.closed
    expected = pd.DataFrame({"name": ["001", "NA"], "NA": [7, 2], "形質\t#1": [np.nan, 1]})
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("fg_format, chunks, trait", [
    (1, ["7\t", "A\n", ""], "PLACEHOLDER"),
    (2, ["taxon\tx", ".1\nA\t", "7\n", ""], "x.1"),
])
def test_read_foreground_file_accepts_nonseekable_stream(fg_format, chunks, trait):
    chunks = iter(chunks)

    class Stream(io.TextIOBase):
        def readable(self):
            return True

        def read(self, size):
            return next(chunks)  # Any further read after EOF fails.

    stream = Stream()
    result = foreground.read_foreground_file({"foreground": stream, "fg_format": fg_format})
    assert not stream.closed
    pd.testing.assert_frame_equal(result, pd.DataFrame({"name": ["A"], trait: [7]}))


@pytest.mark.parametrize("fg_format", [1, 2])
@pytest.mark.parametrize("first, second", [
    (2**53, 2**53 + 1),
    (-(2**63), -(2**63) + 1),
    (2**64 - 2, 2**64 - 1),
])
def test_foreground_large_integer_ids_with_missing_values(fg_format, first, second):
    rows = [('"A\t#1"', first), ("001", ""), ("NA", second), ("B", "NA"), ("C", 0)]
    if fg_format == 1:
        text = "".join(f"{value}\t{name}\n" for name, value in rows)
    else:
        text = "name\ttrait\n" + "".join(f"{name}\t{value}\n" for name, value in rows)
    chunks = iter(text[i:i + 7] for i in range(0, len(text), 7))

    class Stream(io.TextIOBase):
        def read(self, size):
            return next(chunks, "")

    stream = Stream()
    result = foreground.read_foreground_file({"foreground": stream, "fg_format": fg_format})

    assert not stream.closed
    assert result["name"].tolist() == ["A\t#1", "001", "NA", "B", "C"]
    ids = result.iloc[:, 1]
    assert ids.isna().tolist() == [False, True, False, True, False]
    assert list(map(str, foreground._get_non_background_lineages(ids))) == [str(first), str(second)]


@pytest.mark.parametrize("fg_format", [1, 2])
@pytest.mark.parametrize("label", ["1" * 5000, "0" * 4999 + "1"], ids=["long", "zero-padded"])
def test_foreground_preserves_long_decimal_labels_in_mixed_columns(fg_format, label):
    if fg_format == 1:
        text = f"{label}\tA\nai\tB\n"
    else:
        text = f"name\ttrait\nA\t{label}\nB\tai\n"
    result = foreground.read_foreground_file({"foreground": io.StringIO(text), "fg_format": fg_format})

    assert result["name"].tolist() == ["A", "B"]
    assert result.iloc[:, 1].tolist() == [label, "ai"]


def test_foreground_long_decimal_label_with_missing_value_keeps_other_traits_numeric():
    label = "9" * 641
    text = f"name\tlabel\tordinary\nA\t{label}\t7\nB\tNA\t\n"
    result = foreground.read_foreground_file({"foreground": io.StringIO(text), "fg_format": 2})

    pd.testing.assert_frame_equal(result, pd.DataFrame({
        "name": ["A", "B"], "label": [label, np.nan], "ordinary": [7, np.nan],
    }))


def test_foreground_large_ids_preserve_other_trait_inference(tmp_path):
    path = tmp_path / "foreground.tsv.gz"
    text = (
        '# comment\nname\tlarge\tinteger\tmissing\tdecimal\tmixed\n'
        'A\t"-9007199254740993"\t1\t7\t0.25\t001\n'
        'B\tNA\t2\t\t1e3\t"origin,#2"\n'
        'C\t-9007199254740992\t0\t0\t0\t18446744073709551615\n'
        'D\t\t0\t0\t0\tNA\n'
    )
    path.write_bytes(gzip.compress(text.encode()))
    result = foreground.read_foreground_file({"foreground": path, "fg_format": 2})

    assert result["large"].dropna().map(str).tolist() == ["-9007199254740993", "-9007199254740992"]
    pd.testing.assert_frame_equal(result.drop(columns="large"), pd.DataFrame({
        "name": ["A", "B", "C", "D"], "integer": [1, 2, 0, 0], "missing": [7, np.nan, 0, 0],
        "decimal": [0.25, 1e3, 0, 0], "mixed": ["001", "origin,#2", "18446744073709551615", np.nan],
    }))


def test_read_foreground_file_leaves_invalid_stream_open():
    stream = io.StringIO('taxon\tx\t"x"\nA\t1\t2\n')
    with pytest.raises(ValueError, match=r"--fg_format 2.*--foreground.*duplicate"):
        foreground.read_foreground_file({"foreground": stream, "fg_format": 2})
    assert not stream.closed


@pytest.mark.parametrize("rows", [
    "A\tB\t1\n",
    "A\tB\tC\t1\n",
    "A\t1\t\n",
    "A\t1\nB\tC\t2\n",
])
def test_read_foreground_file_rejects_extra_fg_format2_columns(tmp_path, rows):
    path = tmp_path / "foreground.tsv"
    path.write_text("name\ttrait\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=r"--fg_format 2.*columns"):
        foreground.read_foreground_file({"foreground": str(path), "fg_format": 2})


def test_read_foreground_file_keeps_quoted_tabs_and_missing_traits(tmp_path):
    path = tmp_path / "foreground.tsv"
    path.write_text(
        '# comment\n\nname\tfirst\tsecond\n"A\tB"\t7\t1\n\n# comment\n001\t2\t\nNA\t3\n',
        encoding="utf-8",
    )
    result = foreground.read_foreground_file({"foreground": str(path), "fg_format": 2})
    expected = pd.DataFrame({"name": ["A\tB", "001", "NA"], "first": [7, 2, 3], "second": [1, np.nan, np.nan]})
    pd.testing.assert_frame_equal(result, expected)


def test_set_target_label_column_prefers_branch_id_column_over_index_labels():
    # index labels intentionally do not match the branch_id values.
    df = pd.DataFrame(
        {"branch_id": [2, 0, 1], "x": [1, 2, 3]},
        index=[0, 1, 2],
    )
    out = foreground._set_target_label_column(
        df=df.copy(),
        column_name="is_target",
        positive_index=np.array([1], dtype=np.int64),
    )
    assert out.loc[0, "is_target"] == "N"
    assert out.loc[1, "is_target"] == "N"
    assert out.loc[2, "is_target"] == "Y"


def test_mark_dependent_foreground_rows_is_order_invariant_for_pairs():
    cb = pd.DataFrame(
        {
            "branch_id_1": [1, 1, 2, 3],
            "branch_id_2": [5, 3, 5, 4],
            "is_fg_traitA": ["Y", "Y", "Y", "Y"],
        }
    )
    dep = np.array([[5, 1], [5, 2]], dtype=np.int64)
    out = foreground._mark_dependent_foreground_rows(
        cb=cb.copy(deep=True),
        bid_cols=["branch_id_1", "branch_id_2"],
        trait_name="traitA",
        dependent_id_combinations=dep,
    )
    assert out.loc[:, "is_fg_traitA"].tolist() == ["N", "Y", "N", "Y"]


def test_mark_dependent_foreground_rows_is_order_invariant_for_higher_arity():
    cb = pd.DataFrame(
        {
            "branch_id_1": [1, 1, 2],
            "branch_id_2": [2, 2, 3],
            "branch_id_3": [3, 4, 4],
            "is_fg_traitA": ["Y", "Y", "Y"],
        }
    )
    dep = np.array([[3, 2, 1], [4, 3, 2]], dtype=np.int64)
    out = foreground._mark_dependent_foreground_rows(
        cb=cb.copy(deep=True),
        bid_cols=["branch_id_1", "branch_id_2", "branch_id_3"],
        trait_name="traitA",
        dependent_id_combinations=dep,
    )
    assert out.loc[:, "is_fg_traitA"].tolist() == ["N", "Y", "N"]


def test_assign_trait_labels_applies_dependent_mask_to_foreground_only():
    cb = pd.DataFrame(
        {
            "branch_num_fg_traitA": [2, 2, 1, 0],
            "branch_num_mg_traitA": [0, 0, 1, 2],
        }
    )
    out = foreground._assign_trait_labels(
        cb=cb.copy(deep=True),
        trait_name="traitA",
        arity=2,
        is_fg_dependent=np.array([True, False, False, False], dtype=bool),
    )
    assert out.loc[:, "is_fg_traitA"].tolist() == ["N", "Y", "N", "N"]
    assert out.loc[:, "is_mf_traitA"].tolist() == ["N", "N", "Y", "N"]
    assert out.loc[:, "is_mg_traitA"].tolist() == ["N", "N", "N", "Y"]


def test_assign_trait_labels_rejects_mismatched_dependent_mask_length():
    cb = pd.DataFrame(
        {
            "branch_num_fg_traitA": [2, 2],
            "branch_num_mg_traitA": [0, 0],
        }
    )
    with pytest.raises(ValueError, match="did not match cb rows"):
        foreground._assign_trait_labels(
            cb=cb.copy(deep=True),
            trait_name="traitA",
            arity=2,
            is_fg_dependent=np.array([True], dtype=bool),
        )


def test_assign_trait_labels_rejects_mismatched_num_fg_num_mg_length():
    cb = pd.DataFrame(
        {
            "branch_num_fg_traitA": [2, 2],
            "branch_num_mg_traitA": [0, 0],
        }
    )
    with pytest.raises(ValueError, match="num_fg length"):
        foreground._assign_trait_labels(
            cb=cb.copy(deep=True),
            trait_name="traitA",
            arity=2,
            num_fg=np.array([2], dtype=np.int64),
            num_mg=np.array([0, 0], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="num_mg length"):
        foreground._assign_trait_labels(
            cb=cb.copy(deep=True),
            trait_name="traitA",
            arity=2,
            num_fg=np.array([2, 2], dtype=np.int64),
            num_mg=np.array([0], dtype=np.int64),
        )
