
import gzip

import numpy as np
import pytest

from csubst import parser_iqtree
from csubst import tree
from csubst import ete


@pytest.mark.parametrize('bad_first', ['probability', 'site', 'duplicate'])
def test_state_batches_preserve_first_error_before_later_malformed_row(tmp_path, bad_first):
    path = tmp_path / 'states.tsv'
    first = {'probability': 'R\t1\tAAA\t-1\t2\n', 'site': 'R\t0\tAAA\t1\t0\n',
             'duplicate': 'R\t1\tAAA\t1\t0\nR\t1\tAAA\t1\t0\n'}[bad_first]
    path.write_text('Node\tSite\tState\tp_AAA\tp_AAC\n' + first + 'malformed\n')
    expected = {'probability': 'Invalid probability', 'site': 'Unexpected Site', 'duplicate': 'Duplicate Node/Site'}
    with pytest.raises(ValueError, match=expected[bad_first]):
        parser_iqtree._load_internal_state_rows_one_pass(np.zeros((1, 1, 2)), path, ['AAA', 'AAC'], 1,
                                                       {'R': 0}, {'R'}, {'R'}, np.float64)


@pytest.mark.parametrize('boolean_source', [False, True])
def test_missing_masks_selected_nodes_and_polytomy_match_leaf_reference(boolean_source):
    tr = tree.add_numerical_node_labels(ete.PhyloNode('(((A:1):1,B:1,C:1)X:1,D:1)R;', format=1))
    nodes = list(tr.traverse())
    state = np.random.default_rng(8).random((len(nodes), 13, 4))
    state[state < .5] = 0
    selected = [int(ete.get_prop(node, 'numerical_label')) for node in nodes if node.name == 'X']
    options = {'leaf_nonmissing_sites': state.sum(axis=2) != 0} if boolean_source else {'state_tensor': state}
    expected = parser_iqtree._get_internal_site_nonzero_masks_by_leaves(tr, selected_internal_ids=selected,
                                                                     state_tensor=options.get('state_tensor'),
                                                                     leaf_nonmissing_sites=options.get('leaf_nonmissing_sites'))
    actual = parser_iqtree.get_internal_site_nonzero_masks(tr, selected_internal_ids=selected, **options)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_selected_missing_mask_does_not_read_unrelated_leaf_rows():
    tr = ete.PhyloNode('(((A:1,B:1)X:1,C:1)Y:1,D:1)R;', format=1)
    for index, node in enumerate(tr.traverse()):
        ete.set_prop(node, 'numerical_label', index)
    unrelated = next(node for node in ete.iter_leaves(tr) if node.name == 'D')
    ete.set_prop(unrelated, 'numerical_label', 1000)
    selected = [int(ete.get_prop(node, 'numerical_label')) for node in tr.traverse() if node.name == 'X']
    states = np.ones((10, 2, 3)) / 3
    expected = parser_iqtree._get_internal_site_nonzero_masks_by_leaves(tr, states, selected, None)
    actual = parser_iqtree.get_internal_site_nonzero_masks(tr, states, selected)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def _make_state_tensor_g(tmp_path, alignment_text):
    alignment_file = tmp_path / "toy.fa"
    state_file = tmp_path / "toy.state.tsv"
    alignment_file.write_text(alignment_text, encoding="utf-8")
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1\tAAA\t1.0\t0.0\t0.0\n"
        "R\t2\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    tr = tree.add_numerical_node_labels(ete.PhyloNode("(A:1,B:1)R;", format=1))
    return {
        "tree": tr,
        "alignment_file": str(alignment_file),
        "path_iqtree_state": str(state_file),
        "num_input_site": 2,
        "num_input_state": 3,
        "input_data_type": "cdn",
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "float_type": np.float64,
        "ml_anc": False,
    }


def test_fill_leaf_state_matrix_codon_handles_ambiguous_fallback():
    g = {"codon_orders": np.array(["AAA", "AAC", "AAG"], dtype=object)}
    lookup = parser_iqtree._build_unambiguous_codon_lookup(g["codon_orders"])
    state_matrix = np.zeros((7, 3), dtype=np.float64)
    parser_iqtree._fill_leaf_state_matrix_codon(
        seq="AAAAARAAG---AARNNNGAA", state_matrix=state_matrix, g=g, codon_lookup=lookup,
    )
    np.testing.assert_array_equal(state_matrix, [
        [1, 0, 0], [0.5, 0, 0.5], [0, 0, 1], [0, 0, 0], [0.5, 0, 0.5], [0, 0, 0], [0, 0, 0],
    ])


def test_fill_leaf_state_matrix_codon_cython_matches_python_fallback(monkeypatch):
    if (parser_iqtree.parser_iqtree_cy is None) or (not hasattr(parser_iqtree.parser_iqtree_cy, "fill_leaf_state_matrix_codon_unambiguous")):
        pytest.skip("Cython parser_iqtree fast path is unavailable")
    g = {"codon_orders": np.array(["AAA", "AAC", "AAG"], dtype=object)}
    lookup = parser_iqtree._build_unambiguous_codon_lookup(g["codon_orders"])
    seq = "AAAAACNNN"

    monkeypatch.setattr(parser_iqtree, "_can_use_cython_leaf_codon_fill", lambda *args, **kwargs: False)
    expected = np.zeros((3, 3), dtype=np.float64)
    parser_iqtree._fill_leaf_state_matrix_codon(seq=seq, state_matrix=expected, g=g, codon_lookup=lookup)

    monkeypatch.setattr(parser_iqtree, "_can_use_cython_leaf_codon_fill", lambda *args, **kwargs: True)
    observed = np.zeros((3, 3), dtype=np.float64)
    parser_iqtree._fill_leaf_state_matrix_codon(seq=seq, state_matrix=observed, g=g, codon_lookup=lookup)
    np.testing.assert_allclose(observed, expected, atol=1e-12)


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("alignment_text", [
    ">A\nAAAAAC\n>B\nAAGAAG\n",
    ">A\tdescription\r\nAAA \tA\r\nAC\r\n>B extra\r\nAAG\t AAG\r\n",
], ids=["unwrapped", "whitespace"])
def test_get_state_tensor_reads_leaf_sequences_via_ete_compat(tmp_path, compressed, alignment_text):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=alignment_text,
    )
    if compressed:
        alignment_file = tmp_path / "toy.fa.gz"
        alignment_file.write_bytes(gzip.compress(alignment_text.encode("utf-8")))
        g["alignment_file"] = str(alignment_file)
    g["num_input_site"] = parser_iqtree._infer_num_input_site_from_alignment_file(
        g["alignment_file"],
    )
    assert g["num_input_site"] == 2
    out = parser_iqtree.get_state_tensor(g)

    labels = {n.name: ete.get_prop(n, "numerical_label") for n in g["tree"].traverse()}
    np.testing.assert_allclose(out[labels["A"], 0, :], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out[labels["A"], 1, :], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out[labels["B"], 0, :], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(out[labels["B"], 1, :], [0.0, 0.0, 1.0], atol=1e-12)


def test_get_state_tensor_cache_is_immutable(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAGAAG\n",
    )
    g["_cache_state_tensor"] = True
    first = parser_iqtree.get_state_tensor(g)
    second = parser_iqtree.get_state_tensor(g)

    np.testing.assert_array_equal(second, first)
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first[0, 0, 0] = 1.0


def test_get_state_tensor_allows_iqtree_state_without_root_rows(tmp_path):
    alignment_file = tmp_path / "toy_without_root.fa"
    state_file = tmp_path / "toy_without_root.state.tsv"
    alignment_file.write_text(
        ">A\nAAAAAC\n>B\nAAGAAG\n>C\nAAAAAC\n",
        encoding="utf-8",
    )
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "N1\t1\tAAA\t1.0\t0.0\t0.0\n"
        "N1\t2\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    tr = tree.add_numerical_node_labels(
        ete.PhyloNode("((A:1,B:1)N1:1,C:1)R;", format=1)
    )
    g = {
        "tree": tr,
        "alignment_file": str(alignment_file),
        "path_iqtree_state": str(state_file),
        "num_input_site": 2,
        "num_input_state": 3,
        "input_data_type": "cdn",
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "float_type": np.float64,
        "ml_anc": False,
    }

    out = parser_iqtree.get_state_tensor(g)

    labels = {
        node.name: int(ete.get_prop(node, "numerical_label"))
        for node in tr.traverse()
    }
    np.testing.assert_allclose(out[labels["N1"], 0, :], [1.0, 0.0, 0.0])
    assert out[labels["R"], :, :].sum() == 0


def test_get_state_tensor_still_requires_nonroot_internal_rows(tmp_path):
    alignment_file = tmp_path / "toy_missing_internal.fa"
    state_file = tmp_path / "toy_missing_internal.state.tsv"
    alignment_file.write_text(
        ">A\nAAAAAC\n>B\nAAGAAG\n>C\nAAAAAC\n",
        encoding="utf-8",
    )
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1\tAAA\t1.0\t0.0\t0.0\n"
        "R\t2\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    tr = tree.add_numerical_node_labels(
        ete.PhyloNode("((A:1,B:1)N1:1,C:1)R;", format=1)
    )
    g = {
        "tree": tr,
        "alignment_file": str(alignment_file),
        "path_iqtree_state": str(state_file),
        "num_input_site": 2,
        "num_input_state": 3,
        "input_data_type": "cdn",
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "float_type": np.float64,
        "ml_anc": False,
    }

    with pytest.raises(ValueError, match="N1"):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_allows_unnamed_synthetic_internal_node(tmp_path):
    alignment_file = tmp_path / "toy_unnamed_internal.fa"
    state_file = tmp_path / "toy_unnamed_internal.state.tsv"
    alignment_file.write_text(
        ">A\nAAAAAC\n>B\nAAGAAG\n>C\nAAAAAC\n>D\nAAAAAC\n",
        encoding="utf-8",
    )
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "N1\t1\tAAA\t1.0\t0.0\t0.0\n"
        "N1\t2\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    tr = tree.add_numerical_node_labels(
        ete.PhyloNode("((A:1,B:1)N1:1,(C:1,D:1):1)R;", format=1)
    )
    g = {
        "tree": tr,
        "alignment_file": str(alignment_file),
        "path_iqtree_state": str(state_file),
        "num_input_site": 2,
        "num_input_state": 3,
        "input_data_type": "cdn",
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "float_type": np.float64,
        "ml_anc": False,
    }

    out = parser_iqtree.get_state_tensor(g)

    labels = {
        node.name: int(ete.get_prop(node, "numerical_label"))
        for node in tr.traverse()
        if node.name
    }
    np.testing.assert_allclose(out[labels["N1"], 0, :], [1.0, 0.0, 0.0])


def test_get_state_tensor_streams_state_rows_without_pandas_read_csv(tmp_path, monkeypatch):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAAAAC\n",
    )
    state_file = tmp_path / "toy.state.tsv"
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t2\tAAC\t0.0\t1.0\t0.0\n"
        "R\t1\tAAG\t0.0\t0.0\t1.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        parser_iqtree.pd,
        "read_csv",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pandas state load")),
    )

    out = parser_iqtree.get_state_tensor(g)

    root_id = int(ete.get_prop(ete.get_tree_root(g["tree"]), "numerical_label"))
    np.testing.assert_allclose(out[root_id, 0, :], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(out[root_id, 1, :], [0.0, 1.0, 0.0], atol=1e-12)


def test_get_state_tensor_raises_when_leaf_sequence_missing(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n",
    )
    with pytest.raises(AssertionError):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_rejects_leaf_sequence_length_mismatch(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAA\n",
    )
    with pytest.raises(AssertionError, match="Codon site count did not match alignment size"):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_rejects_duplicate_node_site_rows(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAGAAG\n",
    )
    state_file = tmp_path / "toy.state.tsv"
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1\tAAA\t1.0\t0.0\t0.0\n"
        "R\t1\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    g["path_iqtree_state"] = str(state_file)
    with pytest.raises(ValueError, match="Duplicate Node/Site"):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_rejects_non_integer_site_values(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAGAAG\n",
    )
    state_file = tmp_path / "toy_noninteger.state.tsv"
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1.5\tAAA\t1.0\t0.0\t0.0\n"
        "R\t2.0\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    g["path_iqtree_state"] = str(state_file)
    with pytest.raises(ValueError, match="Non-integer Site"):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_rejects_invalid_probability_rows(tmp_path):
    g = _make_state_tensor_g(
        tmp_path=tmp_path,
        alignment_text=">A\nAAAAAC\n>B\nAAGAAG\n",
    )
    state_file = tmp_path / "toy_invalid_probability.state.tsv"
    state_file.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1\tAAA\t0.8\t0.3\t-0.1\n"
        "R\t2\tAAC\t0.0\t1.0\t0.0\n",
        encoding="utf-8",
    )
    g["path_iqtree_state"] = str(state_file)
    with pytest.raises(ValueError, match="Invalid probability"):
        parser_iqtree.get_state_tensor(g)


@pytest.mark.parametrize("state, probabilities", [
    ("AAA", "0.25\t\t0.75\t0"),
    ("AAA", "0.25\t0.75 0\t"),
    ("AAA", "0.25 0.75\t0"),
    ("AAA", "0.25\t0.75\t0\t"),
    ("?", "0.25\t\t0.75"),
    ("?", "\t0.25 0.75\t0"),
    ("???", "0.25\t  \t0.75 0"),
    ("???", "0.25\t0.75\t0junk"),
])
def test_get_state_tensor_requires_one_number_per_probability_field(tmp_path, state, probabilities):
    g = _make_state_tensor_g(tmp_path, ">A\nAAAAAC\n>B\nAAGAAG\n")
    (tmp_path / "toy.state.tsv").write_text(
        "# IQ-TREE\nNode\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "R\t1\tAAA\t1\t0\t0\n"
        f"R\t2\t{state}\t{probabilities}\n"
    )
    with pytest.raises(ValueError, match=r"Malformed \.state probabilities at line 4\b"):
        parser_iqtree.get_state_tensor(g)


def test_get_state_tensor_accepts_padded_exponents_and_skips_unused_probabilities(tmp_path):
    g = _make_state_tensor_g(tmp_path, ">A\nAAAAAC\n>B\nAAGAAG\n")
    (tmp_path / "toy.state.tsv").write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"
        "Other\t1\tAAA\t0.25\t\t0.75\t0\n"
        "R\t1\tAAC\t +2.5E-1  \t .75e+0 \t 0. \n"
        "R\t2\t?\t NaN \t NaN \t NaN \n"
    )
    tensor = parser_iqtree.get_state_tensor(g)
    root = int(ete.get_prop(ete.get_tree_root(g["tree"]), "numerical_label"))
    np.testing.assert_array_equal(tensor[root], [[0.25, 0.75, 0], [0, 0, 0]])


@pytest.mark.parametrize("site", [2, 256, 257])
def test_state_probability_field_error_precedes_later_row_error(tmp_path, site):
    path = tmp_path / "input.state"
    rows = "".join(f"R\t{i}\tAAA\t1\t0\t0\n" for i in range(1, site))
    path.write_text(
        "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n" + rows +
        f"R\t{site}\tAAA\t0.25\t0.75 0\t\nmalformed\n"
    )
    with pytest.raises(ValueError, match=rf"Malformed \.state probabilities at line {site + 1}\b"):
        list(parser_iqtree._iter_validated_internal_state_rows(
            parser_iqtree._iter_state_rows(path), 3, site, {"R"}, np.float64,
        ))


@pytest.mark.parametrize('subcommand', ['search', 'sites', 'scan'])
def test_joint_reads_tips_without_loading_recomputed_internal_posteriors(tmp_path, monkeypatch, subcommand):
    g = _make_state_tensor_g(tmp_path, '>A\nAAAAAC\n>B\nAAGAAG\n')
    expected = parser_iqtree.get_state_tensor(g)
    g.update(subcommand=subcommand, substitution_posterior='joint', nonsyn_recode='no', scan_observation='joint')
    def unexpected_read(**kwargs):
        raise AssertionError('Joint search should not parse unused internal probabilities.')
    monkeypatch.setattr(parser_iqtree, '_load_internal_state_rows_one_pass', unexpected_read)
    actual = parser_iqtree.get_state_tensor(g)
    for node in g['tree'].traverse():
        i = int(ete.get_prop(node, 'numerical_label'))
        if ete.is_leaf(node):
            np.testing.assert_array_equal(actual[i], expected[i])
        else:
            assert not actual[i].any()
    assert g['_endpoint_tip_only_input']


@pytest.mark.parametrize('options', [
    dict(scan_observation='marginal'),
    dict(scan_observation='bridge'),
    dict(scan_observation='joint', drop_invariant_tip_sites=True,
         drop_invariant_tip_sites_mode='zero_sub_mass'),
    dict(scan_observation='joint', nonsyn_recode='SR6'),
])
def test_scan_imports_ancestral_states_when_pre_inference_consumers_need_them(tmp_path, options):
    g = _make_state_tensor_g(tmp_path, '>A\nAAAAAC\n>B\nAAGAAG\n')
    expected = parser_iqtree.get_state_tensor(g)
    g.update(subcommand='scan', substitution_posterior='joint', nonsyn_recode='no')
    g.update(options)
    actual = parser_iqtree.get_state_tensor(g)
    np.testing.assert_array_equal(actual, expected)
    assert not g['_endpoint_tip_only_input']


def test_unsorted_interleaved_state_rows_and_incomplete_last_node(tmp_path):
    state = tmp_path / "interleaved.state"
    header = "Node\tSite\tState\tp_AAA\tp_AAC\n"
    rows = "X\t2\tAAC\t0\t1\nY\t1\tAAA\t1\t0\nX\t1\t???\tnan\tnan\n"
    tensor = np.zeros((2, 2, 2))
    args = (tensor, state, ['AAA', 'AAC'], 2, {'X': 0, 'Y': 1}, {'X', 'Y'}, {'X', 'Y'}, np.float64)
    state.write_text(header + rows)
    with pytest.raises(ValueError, match='Y:1'):
        parser_iqtree._load_internal_state_rows_one_pass(*args)
    state.write_text(header + rows + "Y\t2\tAAC\t0\t1\n")
    assert parser_iqtree._load_internal_state_rows_one_pass(*args) == {'X', 'Y'}
    np.testing.assert_array_equal(tensor, [[[0, 0], [0, 1]], [[1, 0], [0, 1]]])
