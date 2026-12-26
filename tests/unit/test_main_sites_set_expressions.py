import csv
import gzip
import sys
import tarfile
import zipfile
import zlib

import numpy as np
import pandas as pd
import pytest

from csubst import main_sites
from csubst import substitution_sparse
from csubst import ete

try:
    from lzma import LZMAError as XZ_READ_ERROR
except ImportError:
    XZ_READ_ERROR = ImportError


def test_set_expression_requires_parentheses_for_multiple_operators():
    branch_site_bool = {
        1: np.array([True, True, False, False], dtype=bool),
        2: np.array([True, False, True, False], dtype=bool),
        3: np.array([False, True, True, False], dtype=bool),
    }
    tokens = main_sites._tokenize_set_expression("1|2&3")
    with pytest.raises(ValueError, match="Ambiguous --mode set expression"):
        main_sites._evaluate_set_expression_boolean(tokens=tokens, branch_site_bool=branch_site_bool)


def test_set_expression_accepts_same_operator_or_chain_without_parentheses():
    branch_site_bool = {
        1: np.array([True, False, False], dtype=bool),
        2: np.array([True, True, False], dtype=bool),
        3: np.array([True, False, True], dtype=bool),
    }
    tokens = main_sites._tokenize_set_expression("1|2|3")
    out = main_sites._evaluate_set_expression_boolean(tokens=tokens, branch_site_bool=branch_site_bool)
    expected = branch_site_bool[1] | branch_site_bool[2] | branch_site_bool[3]
    np.testing.assert_array_equal(out, expected)


def test_set_expression_accepts_same_operator_and_chain_without_parentheses():
    branch_site_bool = {
        1: np.array([True, False, True, False], dtype=bool),
        2: np.array([True, True, False, False], dtype=bool),
        3: np.array([True, True, True, False], dtype=bool),
    }
    tokens = main_sites._tokenize_set_expression("1&2&3")
    out = main_sites._evaluate_set_expression_boolean(tokens=tokens, branch_site_bool=branch_site_bool)
    expected = branch_site_bool[1] & branch_site_bool[2] & branch_site_bool[3]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("mode_expression", ["1^2^3", "1-2-3"])
def test_set_expression_rejects_same_operator_chain_for_xor_and_difference(mode_expression):
    branch_site_bool = {
        1: np.array([True, False, False], dtype=bool),
        2: np.array([True, True, False], dtype=bool),
        3: np.array([True, False, True], dtype=bool),
    }
    tokens = main_sites._tokenize_set_expression(mode_expression)
    with pytest.raises(ValueError, match="Ambiguous --mode set expression"):
        main_sites._evaluate_set_expression_boolean(tokens=tokens, branch_site_bool=branch_site_bool)


def test_set_expression_accepts_parenthesized_order():
    branch_site_bool = {
        1: np.array([True, True, False, False], dtype=bool),
        2: np.array([True, False, True, False], dtype=bool),
        3: np.array([False, True, True, False], dtype=bool),
    }
    tokens = main_sites._tokenize_set_expression("1|(2&3)")
    out = main_sites._evaluate_set_expression_boolean(tokens=tokens, branch_site_bool=branch_site_bool)
    expected = branch_site_bool[1] | (branch_site_bool[2] & branch_site_bool[3])
    np.testing.assert_array_equal(out, expected)


def test_add_set_mode_columns_evaluates_set_expression():
    df = pd.DataFrame(
        {
            "N_sub_1": [0.9, 0.2, 0.9, 0.1],
            "N_sub_5": [0.1, 0.9, 0.9, 0.9],
            "N_sub_25": [0.9, 0.9, 0.1, 0.9],
        }
    )
    g = {"mode": "set", "set_stat_type": "any", "mode_expression": "((1|5)-0)&25", "min_single_prob": 0.8}
    out = main_sites.add_set_mode_columns(df=df.copy(), g=g)
    # (1|5) => [T,T,T,T], minus root(0)=same, intersect 25 => [T,T,F,T]
    assert out["N_set_expr"].tolist() == [True, True, False, True]
    # PP is propagated by expression rules: OR=max, minus keeps LHS, AND=min.
    np.testing.assert_allclose(out["N_set_expr_prob"].to_numpy(), [0.9, 0.9, 0.0, 0.9], atol=1e-12)


def test_add_set_mode_columns_supports_xor_and_parentheses():
    df = pd.DataFrame(
        {
            "N_sub_1": [0.9, 0.1, 0.9, 0.1],
            "N_sub_5": [0.1, 0.9, 0.9, 0.1],
            "N_sub_9": [0.1, 0.1, 0.9, 0.9],
        }
    )
    g = {"mode": "set", "set_stat_type": "any", "mode_expression": "(1^5)&9", "min_single_prob": 0.8}
    out = main_sites.add_set_mode_columns(df=df.copy(), g=g)
    # 1^5 => [T,T,F,F], intersect 9 => [F,F,F,F]
    assert out["N_set_expr"].tolist() == [False, False, False, False]
    np.testing.assert_allclose(out["N_set_expr_prob"].to_numpy(), [0.0, 0.0, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    ("mode_expression", "expected_bool", "expected_prob"),
    [
        ("1|2", [True, True, True, False], [0.9, 0.9, 0.8, 0.0]),
        ("1&2", [False, True, False, False], [0.0, 0.8, 0.0, 0.0]),
        ("1-2", [True, False, False, False], [0.9, 0.0, 0.0, 0.0]),
        ("1^2", [True, False, True, False], [0.9, 0.0, 0.8, 0.0]),
    ],
)
def test_add_set_mode_columns_operator_probability_rules(mode_expression, expected_bool, expected_prob):
    df = pd.DataFrame(
        {
            "N_sub_1": [0.9, 0.9, 0.7, 0.1],
            "N_sub_2": [0.4, 0.8, 0.8, 0.2],
        }
    )
    g = {"mode": "set", "set_stat_type": "any", "mode_expression": mode_expression, "min_single_prob": 0.8}
    out = main_sites.add_set_mode_columns(df=df.copy(), g=g)
    assert out["N_set_expr"].tolist() == expected_bool
    np.testing.assert_allclose(out["N_set_expr_prob"].to_numpy(), expected_prob, atol=1e-12)


@pytest.mark.parametrize(
    ("set_stat_type", "expected_prob"),
    [
        ("any", 1.0),
        ("spe", 0.9),
    ],
)
def test_add_set_mode_columns_set_stat_type_changes_channelwise_aggregation(set_stat_type, expected_prob):
    # Toy example (1 site, 2 states):
    # branch 1: 0->1 is high (0.9), 1->0 is low (0.1)
    # branch 3: 0->1 is low  (0.1), 1->0 is high (0.9)
    # For expression 1|3:
    #   any: (1.0 | 1.0) -> 1.0
    #   spe: channel-wise OR then max channel -> 0.9
    on_tensor = np.zeros((4, 1, 1, 2, 2), dtype=float)
    on_tensor[1, 0, 0, 0, 1] = 0.9
    on_tensor[1, 0, 0, 1, 0] = 0.1
    on_tensor[3, 0, 0, 0, 1] = 0.1
    on_tensor[3, 0, 0, 1, 0] = 0.9
    df = pd.DataFrame(
        {
            "N_sub_1": [1.0],
            "N_sub_3": [1.0],
        }
    )
    g = {
        "mode": "set",
        "set_stat_type": set_stat_type,
        "mode_expression": "1|3",
        "min_single_prob": 0.5,
    }
    out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=on_tensor)
    assert out["N_set_expr"].tolist() == [True]
    np.testing.assert_allclose(out["N_set_expr_prob"].to_numpy(), [expected_prob], atol=1e-12)


def test_add_set_mode_columns_spe_labels_use_nonsyn_state_orders():
    on_tensor = np.zeros((2, 1, 1, 2, 2), dtype=float)
    on_tensor[1, 0, 0, 0, 1] = 0.9
    df = pd.DataFrame({"N_sub_1": [0.9]})
    g = {
        "mode": "set",
        "set_stat_type": "spe",
        "mode_expression": "1",
        "min_single_prob": 0.5,
        "amino_acid_orders": np.array(["A", "V", "T", "I"], dtype=object),
        "nonsyn_state_orders": np.array(["AGPST", "C"], dtype=object),
    }

    out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=on_tensor)

    assert out["N_set_expr_channel_label"].tolist() == ["X→C"]


def test_add_set_mode_columns_accepts_sparse_branch_tensors_for_spe():
    dense = np.zeros((4, 2, 1, 2, 2), dtype=float)
    dense[1, 0, 0, 0, 1] = 0.9
    dense[3, 0, 0, 0, 1] = 0.2
    dense[1, 1, 0, 1, 0] = 0.3
    dense[3, 1, 0, 1, 0] = 0.8
    sparse = substitution_sparse.SparseSubstitutionTensor.from_dense(dense)
    df = pd.DataFrame({"codon_site_alignment": [0, 1]})
    g = {
        "mode": "set",
        "set_stat_type": "spe",
        "mode_expression": "1|3",
        "min_single_prob": 0.5,
        "amino_acid_orders": np.array(["A", "B"], dtype=object),
    }

    dense_out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=dense)
    sparse_out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=sparse)

    assert sparse_out["N_set_expr"].tolist() == dense_out["N_set_expr"].tolist()
    np.testing.assert_allclose(
        sparse_out["N_set_expr_prob"].to_numpy(),
        dense_out["N_set_expr_prob"].to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        sparse_out["N_set_expr_channel_index"].to_numpy(),
        dense_out["N_set_expr_channel_index"].to_numpy(),
    )


def test_add_set_mode_columns_supports_all_other_symbol(tiny_tree):
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}
    a_id = labels["A"]
    c_id = labels["C"]
    b_id = labels["B"]
    x_id = labels["X"]
    n_site = 3
    max_id = max([int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()])
    on_tensor = np.zeros((max_id + 1, n_site, 1, 1, 1), dtype=float)
    # Site 0: target-only substitution on A branch.
    on_tensor[a_id, 0, 0, 0, 0] = 0.9
    # Site 1: target on A and another-branch substitution on B.
    on_tensor[a_id, 1, 0, 0, 0] = 0.9
    on_tensor[b_id, 1, 0, 0, 0] = 0.9
    # Site 2: target-only substitution on C branch.
    on_tensor[c_id, 2, 0, 0, 0] = 0.9
    # Keep one internal non-target branch explicitly below threshold at all sites.
    on_tensor[x_id, :, 0, 0, 0] = 0.1
    df = pd.DataFrame(
        {
            "N_sub_{}".format(a_id): [0.9, 0.9, 0.0],
            "N_sub_{}".format(c_id): [0.0, 0.0, 0.9],
        }
    )
    g = {
        "mode": "set",
        "set_stat_type": "any",
        "mode_expression": "({}|{})-A".format(a_id, c_id),
        "min_single_prob": 0.8,
        "tree": tiny_tree,
    }
    out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=on_tensor)
    assert out["N_set_expr"].tolist() == [True, False, True]
    np.testing.assert_allclose(out["N_set_expr_prob"].to_numpy(), [0.9, 0.0, 0.9], atol=1e-12)
    assert out["N_set_other"].tolist() == [False, True, False]
    np.testing.assert_allclose(out["N_set_other_prob"].to_numpy(), [0.1, 0.9, 0.1], atol=1e-12)
    np.testing.assert_allclose(out["S_set_other_prob"].to_numpy(), [0.0, 0.0, 0.0], atol=1e-12)
    assert out["N_set_A"].tolist() == [False, True, False]
    np.testing.assert_allclose(out["N_set_A_prob"].to_numpy(), [0.1, 0.9, 0.1], atol=1e-12)
    np.testing.assert_allclose(out["S_set_A_prob"].to_numpy(), [0.0, 0.0, 0.0], atol=1e-12)


def test_add_set_mode_columns_all_other_accepts_sparse_tensors(tiny_tree):
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}
    a_id = labels["A"]
    c_id = labels["C"]
    b_id = labels["B"]
    x_id = labels["X"]
    n_site = 3
    max_id = max([int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()])
    on_dense = np.zeros((max_id + 1, n_site, 1, 1, 1), dtype=float)
    os_dense = np.zeros((max_id + 1, n_site, 1, 1, 1), dtype=float)
    on_dense[a_id, 0, 0, 0, 0] = 0.9
    on_dense[a_id, 1, 0, 0, 0] = 0.9
    on_dense[b_id, 1, 0, 0, 0] = 0.9
    on_dense[c_id, 2, 0, 0, 0] = 0.9
    on_dense[x_id, :, 0, 0, 0] = 0.1
    os_dense[b_id, 1, 0, 0, 0] = 0.4
    on_sparse = substitution_sparse.SparseSubstitutionTensor.from_dense(on_dense)
    os_sparse = substitution_sparse.SparseSubstitutionTensor.from_dense(os_dense)
    df = pd.DataFrame(
        {
            "N_sub_{}".format(a_id): [0.9, 0.9, 0.0],
            "N_sub_{}".format(c_id): [0.0, 0.0, 0.9],
        }
    )
    g = {
        "mode": "set",
        "set_stat_type": "any",
        "mode_expression": "({}|{})-A".format(a_id, c_id),
        "min_single_prob": 0.8,
        "tree": tiny_tree,
    }

    dense_out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=on_dense, OS_tensor=os_dense)
    sparse_out = main_sites.add_set_mode_columns(df=df.copy(), g=g, ON_tensor=on_sparse, OS_tensor=os_sparse)

    assert sparse_out["N_set_expr"].tolist() == dense_out["N_set_expr"].tolist()
    assert sparse_out["N_set_other"].tolist() == dense_out["N_set_other"].tolist()
    np.testing.assert_allclose(
        sparse_out[["N_set_expr_prob", "N_set_other_prob", "S_set_other_prob"]].to_numpy(dtype=float),
        dense_out[["N_set_expr_prob", "N_set_other_prob", "S_set_other_prob"]].to_numpy(dtype=float),
        atol=1e-12,
    )


def test_resolve_site_jobs_intersection_fg_reads_cb_file(tmp_path, tiny_tree):
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}
    cb_path = tmp_path / "cb.tsv"
    pd.DataFrame(
        {
            "branch_id_1": [labels["A"], labels["B"]],
            "branch_id_2": [labels["C"], labels["C"]],
            "is_fg_demo": ["Y", "N"],
        }
    ).to_csv(cb_path, sep="\t", index=False)
    g = {
        "tree": tiny_tree,
        "mode": "intersection",
        "branch_id": "fg",
        "cb_file": str(cb_path),
    }
    out = main_sites.resolve_site_jobs(g)
    assert len(out["site_jobs"]) == 1
    np.testing.assert_array_equal(out["site_jobs"][0]["branch_ids"], [labels["A"], labels["C"]])


@pytest.mark.parametrize("fg_value", ["y", "yes", "true", "1", " T ", True])
def test_resolve_site_jobs_intersection_fg_accepts_truthy_fg_values(tmp_path, tiny_tree, fg_value):
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}
    cb_path = tmp_path / "cb.tsv"
    pd.DataFrame(
        {
            "branch_id_1": [labels["A"], labels["B"]],
            "branch_id_2": [labels["C"], labels["C"]],
            "is_fg_demo": [fg_value, "N"],
        }
    ).to_csv(cb_path, sep="\t", index=False)
    g = {
        "tree": tiny_tree,
        "mode": "intersection",
        "branch_id": "fg",
        "cb_file": str(cb_path),
    }
    out = main_sites.resolve_site_jobs(g)
    assert len(out["site_jobs"]) == 1
    np.testing.assert_array_equal(out["site_jobs"][0]["branch_ids"], [labels["A"], labels["C"]])


def test_resolve_site_jobs_intersection_fg_rejects_non_integer_branch_ids(tmp_path, tiny_tree):
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}
    cb_path = tmp_path / "cb.tsv"
    pd.DataFrame(
        {
            "branch_id_1": [float(labels["A"]) + 0.5],
            "branch_id_2": [labels["C"]],
            "is_fg_demo": ["Y"],
        }
    ).to_csv(cb_path, sep="\t", index=False)
    g = {
        "tree": tiny_tree,
        "mode": "intersection",
        "branch_id": "fg",
        "cb_file": str(cb_path),
    }
    with pytest.raises(ValueError, match="integer-like"):
        main_sites.resolve_site_jobs(g)


@pytest.fixture
def ids(tiny_tree):
    return {n.name: int(ete.get_prop(n, "numerical_label")) for n in tiny_tree.traverse()}


def _resolve_fg_jobs(tiny_tree, cb_path):
    g = {"tree": tiny_tree, "mode": "intersection", "branch_id": "fg", "cb_file": str(cb_path)}
    return main_sites.resolve_site_jobs(g)["site_jobs"]


def test_resolve_site_jobs_fg_preserves_numeric_flags_and_order_across_traits(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(
        "branch_id_2\tis_fg_first\tbranch_id_1\tis_fg_second\tnote\n"
        "{C}\t1\t{A}\tN\n"
        "invalid\t\t{A}\tN\n"
        "{B}\tNA\t{C}\t YeS \n"
        "{A}\t1\t{B}\n"
        "{C}\t1\t{A}\tY\n".format(**ids),
        encoding="utf-8",
    )
    jobs = _resolve_fg_jobs(tiny_tree, cb_path)
    assert [job["branch_ids"].tolist() for job in jobs] == [
        [ids["C"], ids["A"]],
        [ids["B"], ids["C"]],
        [ids["A"], ids["B"]],
        [ids["C"], ids["A"]],
    ]


def test_resolve_site_jobs_fg_reads_quoted_gzip_records(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.tsv.gz"
    with gzip.open(cb_path, "wt", encoding="utf-8-sig", newline="") as handle:
        handle.write(
            '\n   \n"branch_id_1"\tnote\tbranch_id_2\tis_fg\n'
            '"{B}.00"\t"tab\tand ""quote""\nsecond line"\t"+{A}"\t"1"\n'.format(**ids)
        )
    jobs = _resolve_fg_jobs(tiny_tree, cb_path)
    assert [job["branch_ids"].tolist() for job in jobs] == [[ids["B"], ids["A"]]]


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize(
    "text, line",
    [
        ("branch_id_1\tis_fg\n{A}\tY\n{B}\t1\x00\n", 3),
        ("branch_id_1\tis_fg\tno\x00te\n{A}\tY\n", 1),
        ("branch_id_1\tis_fg\tnote\n{A}\tY\t#\x00\n", 2),
        ("branch_id_1\tis_fg\n{A}\tY\nignored\x00\tN", 3),
        ('\r\nbranch_id_1\tis_fg\tnote\r\n{A}\tY\t"first\r\nmid\x00dle\r\nlast"\r\n', 4),
    ],
    ids=["flag", "header", "unused", "unselected", "multiline"],
)
def test_resolve_site_jobs_fg_rejects_nul_on_physical_line(tmp_path, tiny_tree, ids, text, line, compressed):
    cb_path = tmp_path / ("cb.tsv.gz" if compressed else "cb.tsv")
    data = text.format(**ids).encode("utf-8-sig")
    cb_path.write_bytes(gzip.compress(data) if compressed else data)
    with pytest.raises(ValueError, match=rf"--cb_file.*line {line}:.*NUL") as error:
        _resolve_fg_jobs(tiny_tree, cb_path)
    assert str(cb_path) in str(error.value)


@pytest.mark.parametrize("rows, line", [("{C}\t{A}\t1\tY\n", 2), ("{A}\t{B}\tY\n{C}\t{A}\tN\t\n", 3)])
def test_resolve_site_jobs_fg_rejects_overwide_records(tmp_path, tiny_tree, ids, rows, line):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text("branch_id_1\tbranch_id_2\tis_fg\n" + rows.format(**ids), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"--cb_file.*line {line}.*header"):
        _resolve_fg_jobs(tiny_tree, cb_path)


@pytest.mark.parametrize("duplicate", ["branch_id_1", "is_fg_a"])
def test_resolve_site_jobs_fg_rejects_duplicate_headers(tmp_path, tiny_tree, ids, duplicate):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(
        f'branch_id_1\tis_fg_a\t"{duplicate}"\n'
        f'{ids["A"]}\tY\t{ids["B"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"--cb_file.*duplicate.*{duplicate}"):
        _resolve_fg_jobs(tiny_tree, cb_path)


@pytest.mark.parametrize(
    "last_field, reason",
    [
        ("", "integer-like"),
        ("\tNA", "integer-like"),
        ("\t{A}.0", "duplicate"),
        ("\t{R}", "root"),
        ("\t9999", "unknown"),
        ("\t9223372036854775808", "range"),
    ],
)
def test_resolve_site_jobs_fg_reports_invalid_selected_row(tmp_path, tiny_tree, ids, last_field, reason):
    cb_path = tmp_path / "cb.tsv"
    rows = "{A}\tY\t{B}\n{A}\t1" + last_field + "\n"
    cb_path.write_text("branch_id_1\tis_fg\tbranch_id_2\n" + rows.format(**ids), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"--cb_file.*line 3.*{reason}"):
        _resolve_fg_jobs(tiny_tree, cb_path)


def test_resolve_site_jobs_fg_reads_large_quoted_field(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.tsv"
    limit = csv.field_size_limit()
    note = "x" * 150_000
    cb_path.write_text(
        "branch_id_1\tis_fg_first\tnote\tis_fg_second\n"
        f'{ids["A"]}\tNA\t"{note}\t""quoted""\nmore"\t1\n',
        encoding="utf-8",
    )
    jobs = _resolve_fg_jobs(tiny_tree, cb_path)
    assert [job["branch_ids"].tolist() for job in jobs] == [[ids["A"]]]
    assert csv.field_size_limit() == limit


@pytest.mark.parametrize("note", ['"unclosed', '"closed"extra'])
def test_resolve_site_jobs_fg_rejects_malformed_quoted_field(tmp_path, tiny_tree, ids, note):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(f'branch_id_1\tis_fg\tnote\n{ids["B"]}\tY\t{note}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"--cb_file.*line 2.*quot"):
        _resolve_fg_jobs(tiny_tree, cb_path)


def test_resolve_site_jobs_fg_rejects_late_overwide_unselected_row(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(
        f'branch_id_1\tis_fg\n{ids["A"]}\tY\n' + "ignored\tN\n" * 100_000 + "ignored\tN\t\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"--cb_file.*line 100003.*header"):
        _resolve_fg_jobs(tiny_tree, cb_path)


def test_resolve_site_jobs_fg_accepts_integral_exponents_only_for_ids(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(
        "branch_id_1\tbranch_id_2\tis_fg\n"
        "invalid\tignored\t1e0\n"
        f'{ids["B"]}e0\t"+{ids["C"]}0E-1"\t1\n',
        encoding="utf-8",
    )
    jobs = _resolve_fg_jobs(tiny_tree, cb_path)
    assert [job["branch_ids"].tolist() for job in jobs] == [[ids["B"], ids["C"]]]


@pytest.mark.parametrize(
    "value, reason",
    [
        ("1.00000000000000000000000000001e0", "integer-like"),
        ("1e-10000", "integer-like"),
        ("9007199254740993e0", "unknown.*9007199254740993"),
        ("9223372036854775808e0", "range"),
        ("1e10000", "range"),
    ],
)
def test_resolve_site_jobs_fg_validates_exponents_exactly(tmp_path, tiny_tree, value, reason):
    cb_path = tmp_path / "cb.tsv"
    cb_path.write_text(f"branch_id_1\tis_fg\n{value}\tY\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"--cb_file.*line 2.*{reason}"):
        _resolve_fg_jobs(tiny_tree, cb_path)


@pytest.mark.parametrize("end", [1, -4], ids=["header", "trailer"])
def test_resolve_site_jobs_fg_reports_truncated_gzip(tmp_path, tiny_tree, ids, end):
    cb_path = tmp_path / "cb.tsv.gz"
    data = f'branch_id_1\tis_fg\n{ids["A"]}\tY\n'.encode()
    cb_path.write_bytes(gzip.compress(data)[:end])
    with pytest.raises(ValueError, match=r"--cb_file.*cb\.tsv\.gz"):
        _resolve_fg_jobs(tiny_tree, cb_path)


def _assert_cb_read_error(tiny_tree, cb_path, cause):
    with pytest.raises(ValueError, match="--cb_file") as error:
        _resolve_fg_jobs(tiny_tree, cb_path)
    assert str(cb_path) in str(error.value)
    assert "line " not in str(error.value)
    assert isinstance(error.value.__cause__, cause)
    assert str(error.value.__cause__) in str(error.value)


def test_resolve_site_jobs_fg_reports_unreadable_input(tmp_path, tiny_tree):
    _assert_cb_read_error(tiny_tree, tmp_path / "missing.tsv", FileNotFoundError)
    _assert_cb_read_error(tiny_tree, tmp_path, OSError)


@pytest.mark.parametrize("padding", [0, 10_000])
def test_resolve_site_jobs_fg_reports_invalid_utf8_without_guessing_line(tmp_path, tiny_tree, ids, padding):
    cb_path = tmp_path / "cb.tsv"
    data = f'branch_id_1\tis_fg\n{ids["A"]}\tY\n'.encode()
    cb_path.write_bytes(data + b"ignored\tN\n" * padding + b"\xff")
    _assert_cb_read_error(tiny_tree, cb_path, UnicodeDecodeError)


@pytest.mark.parametrize(
    "suffix, data, cause",
    [
        # A valid gzip header followed by a reserved DEFLATE block type.
        (".gz", gzip.compress(b"")[:10] + b"\x07", zlib.error),
        (".bz2", b"invalid", OSError),
        (".xz", b"invalid", XZ_READ_ERROR),
        (".zip", b"invalid", zipfile.BadZipFile),
        (".tar", b"invalid", tarfile.ReadError),
    ],
    ids=["deflate", "bz2", "xz", "zip", "tar"],
)
def test_resolve_site_jobs_fg_reports_invalid_compression(tmp_path, tiny_tree, suffix, data, cause):
    cb_path = tmp_path / ("cb.tsv" + suffix)
    cb_path.write_bytes(data)
    _assert_cb_read_error(tiny_tree, cb_path, cause)


def test_resolve_site_jobs_fg_reports_missing_lzma(tmp_path, tiny_tree, monkeypatch):
    monkeypatch.setitem(sys.modules, "lzma", None)
    cb_path = tmp_path / "cb.tsv.xz"
    cb_path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match=r"--cb_file .*cb\.tsv\.xz: .*lzma support") as error:
        _resolve_fg_jobs(tiny_tree, cb_path)
    assert isinstance(error.value.__cause__, ImportError)


def test_resolve_site_jobs_fg_requires_one_zip_member(tmp_path, tiny_tree, ids):
    cb_path = tmp_path / "cb.zip"
    data = f'branch_id_1\tnote\tis_fg\n{ids["B"]}\t#literal\t1\n'
    with zipfile.ZipFile(cb_path, "w") as archive:
        archive.writestr("one.tsv", data)
    jobs = _resolve_fg_jobs(tiny_tree, cb_path)
    assert [job["branch_ids"].tolist() for job in jobs] == [[ids["B"]]]
    with zipfile.ZipFile(cb_path, "a") as archive:
        archive.writestr("two.tsv", data)
    _assert_cb_read_error(tiny_tree, cb_path, ValueError)
