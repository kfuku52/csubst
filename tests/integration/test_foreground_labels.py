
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


@pytest.mark.parametrize("fg_format, contents", [(1, "1\t\n"), (2, "name\ttrait\n\t1\n")])
def test_read_foreground_file_rejects_empty_sequence_name(tmp_path, fg_format, contents):
    path = tmp_path / "foreground.tsv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="sequence name"):
        foreground.read_foreground_file({"foreground": str(path), "fg_format": fg_format})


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
