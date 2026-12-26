import gzip

import numpy as np
import pytest

from csubst import ete, main_inspect, parser_iqtree, tree


HEADER = "Node\tSite\tState\tp_AAA\tp_AAC\tp_AAG\n"


def _context(tmp_path, newick="(A:1,B:1)R;", sites=2):
    tr = tree.add_numerical_node_labels(ete.PhyloNode(newick, format=1))
    return {
        "tree": tr,
        "num_node": len(list(tr.traverse())),
        "num_input_site": sites,
        "num_input_state": 3,
        "state_probability_columns": ["p_AAA", "p_AAC", "p_AAG"],
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "amino_acid_orders": np.array(["K", "N"]),
        "synonymous_indices": {"K": [0, 2], "N": [1]},
        "float_type": np.float64,
        "float_tol": 1e-9,
        "iqtree_state": str(tmp_path / "input.state"),
    }


def _stream(g, selected):
    return main_inspect._stream_internal_states_for_fast_inspect(
        g, np.array(selected, dtype=np.int64), main_inspect._get_fast_aa_alignment_config(g)
    )


@pytest.fixture
def inspect_context(tmp_path, monkeypatch):
    alignment = tmp_path / "input.fa"
    alignment.write_text(">A\nAAAAAG\n>B\nAACAAG\n>C\nAAGAAC\n")
    foreground = tmp_path / "foreground.tsv"
    foreground.write_text("1\tA\n")
    g = _context(tmp_path, "((A:1,B:1)R:1,C:1);")
    g.update(
        alignment_file=str(alignment), outdir=str(tmp_path / "out"), genetic_code=1,
        substitution_posterior="marginal", plot_state_codon="2",
        foreground=str(foreground), fg_format=1, fg_stem_only=False, mg_parent=True, mg_sister=False,
    )
    # Supply prepared tree and model metadata, keeping foreground and output handling live.
    monkeypatch.setattr(tree, "read_treefile", lambda context: context)
    for name in ("generate_intermediate_files", "annotate_tree", "read_input"):
        monkeypatch.setattr(main_inspect.parser_misc, name, lambda context, **kwargs: context)
    return g


@pytest.mark.parametrize(
    "last_rows, error",
    [
        ("R\t1\tAAA\t-0.1\t1.1\t0\n", "Invalid probability"),
        ("R\t1\tAAA\tNaN\t1\t0\n", "Invalid probability"),
        ("R\t1\tAAA\tinf\t0\t0\n", "Invalid probability"),
        ("R\t1\tAAA\t0.8\t0.1\t0\n", "sum to 0.9"),
        ("R\t1\tAAA\t1\t0\n", "expected 3, observed 2"),
        ("R\t1\tAAA\t1\t0\t0\t0\n", "expected 3, observed 4"),
        ("R\t1\t???\t1\t0\n", "expected 3, observed 2"),
        ("R\t1\tAAA\t0.25\t\t0.75\t0\n", r"Malformed \.state probabilities at line 3\b"),
        ("R\t1\t???\t0.25\t0.75 0\t\n", r"Malformed \.state probabilities at line 3\b"),
        ("R\t1\t?\t0.25\t \t0.75\v0\n", r"Malformed \.state probabilities at line 3\b"),
        ("R\t2\tAAA\t0.25\t\t0.75\t0\n", "Duplicate Node/Site"),
        ("R\t0\tAAA\t0.25\t0.75 0\t\n", "Unexpected Site labels"),
        ("R\t1\tAAA\t-1\t2\t0\nR\t2\tAAA\t0.25\t\t0.75\t0\n", "Invalid probability"),
        ("R\t1.5\tAAA\t1\t0\t0\n", "Non-integer Site"),
        ("R\tNaN\tAAA\t1\t0\t0\n", "Non-numeric Site"),
        ("R\t0\tAAA\t1\t0\t0\n", "Unexpected Site labels"),
        ("R\t3\tAAA\t1\t0\t0\n", "Unexpected Site labels"),
        ("R\t1\tAAA\n", "Malformed .state row at line 3"),
        ("", "Unexpected number of unique Site rows"),
        ("R\t1\tAAA\t-1\t2\t0\nmalformed\n", "Invalid probability"),
        ("R\t2.0\tAAA\t-1\t2\t0\nmalformed\n", "Duplicate Node/Site"),
    ],
)
def test_invalid_state_stops_inspect_before_output(tmp_path, monkeypatch, inspect_context, last_rows, error):
    # The requested site is already available when the bad input is encountered.
    (tmp_path / "input.state").write_text(HEADER + "R\t2\tAAG\t0\t0\t1\n" + last_rows)

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid state input reached output or standard state loading")

    for name in ("_run_standard_unfiltered_outputs", "_write_fast_unfiltered_alignments",
                 "_plot_fast_unfiltered_state_trees", "_finalize_inspect_outputs"):
        monkeypatch.setattr(main_inspect, name, unexpected)
    with pytest.raises(ValueError, match=error):
        main_inspect.main_inspect(inspect_context)
    assert not list((tmp_path / "out").iterdir())


def test_valid_states_write_foreground_and_alignments(tmp_path, monkeypatch, inspect_context):
    (tmp_path / "input.state").write_text(HEADER + "R\t1\tAAA\t1\t0\t0\nR\t2\t???\t0\t0\t1\n")
    monkeypatch.setattr(tree, "plot_state_tree_selected_sites", lambda **kwargs: [])
    monkeypatch.setattr(main_inspect, "_finalize_inspect_outputs", lambda context: context)
    main_inspect.main_inspect(inspect_context)
    outdir = tmp_path / "out"
    assert (outdir / "csubst_foreground_branch.txt").read_text() == "0\n"
    assert (outdir / "csubst_marginal_branch.txt").read_text() == "2\n"
    assert ">R\nAAA---\n" in (outdir / "csubst_alignment_codon.fa").read_text()
    assert ">R\nK-\n" in (outdir / "csubst_alignment_aa.fa").read_text()
    assert "foreground_branch_txt" in (outdir / "csubst_outputs.tsv").read_text()


@pytest.mark.parametrize("sites, chunk_size", [(2, 3), (2, 1), (256, 128)])
def test_duplicate_site_within_and_across_chunks(tmp_path, monkeypatch, sites, chunk_size):
    monkeypatch.setattr(main_inspect, "_FAST_STATE_PLOT_CHUNK_ROWS", chunk_size)
    rows = "".join(f"R\t{site}\tAAA\t1\t0\t0\n" for site in range(1, sites + 1))
    (tmp_path / "input.state").write_text(HEADER + rows + "R\t1.0\tAAG\t0\t0\t1\n")
    with pytest.raises(ValueError, match="Duplicate Node/Site.*R:1"):
        _stream(_context(tmp_path, sites=sites), [1])


def test_sum_tolerance_uses_input_dtype(tmp_path):
    g = _context(tmp_path, sites=1)
    (tmp_path / "input.state").write_text(HEADER + "R\t1\tAAA\t1.001\t0\t0\n")
    # In float32 this rounds just above the absolute tolerance of 0.001.
    _, _, subset = _stream(g, [0])
    assert subset.max() == 1.001
    g["float_type"] = np.float32
    with pytest.raises(ValueError, match="expected 1"):
        _stream(g, [0])


@pytest.mark.parametrize("ml_anc", [False, True])
def test_literal_names_unknowns_and_selected_order(tmp_path, monkeypatch, ml_anc):
    g = _context(tmp_path, "((A:1,B:1)001:1,C:1)NA;", sites=3)
    state_path = tmp_path / "resolved.state.gz"
    g.update(path_iqtree_state=str(state_path), float_type=np.float32, ml_anc=ml_anc, float_tol=0)
    with gzip.open(state_path, "wt") as handle:
        handle.write("# IQ-TREE\n" + HEADER)
        handle.write(
            "001\t3\tAAC\t0.3\t0.4\t0.3\n"
            "NA\t2\tAAA\t1\t0\t0\n"
            "001\t1\t???\t0.8\t0.2\t0\n"
            "NA\t1\tAAG\t0\t0\t0.9995\n"
            "NA\t3\t?\t0\t1\t0\n"
            "001\t2\t???\tNaN\tNaN\tNaN\n"
        )
    monkeypatch.setattr(main_inspect, "_FAST_STATE_PLOT_CHUNK_ROWS", 2)
    codon, aa, subset = _stream(g, [2, 0])
    ids = {n.name: int(ete.get_prop(n, "numerical_label")) for n in g["tree"].traverse()}
    assert subset.shape == (g["num_node"], 2, 3)
    assert subset.dtype == np.float32
    np.testing.assert_array_equal(codon[ids["001"]], [-1, -1, 1])
    np.testing.assert_array_equal(aa[ids["001"]], [-1, -1, 1 if ml_anc else 0])
    np.testing.assert_array_equal(codon[ids["NA"]], [2, 0, -1])
    np.testing.assert_array_equal(aa[ids["NA"]], [0, 0, -1])
    expected = np.zeros_like(subset)
    expected[ids["001"], 0] = [0, 1, 0] if ml_anc else [0.3, 0.4, 0.3]
    expected[ids["NA"], 1, 2] = 1 if ml_anc else 0.9995
    np.testing.assert_array_equal(subset, expected)


def test_missing_named_internal_node_is_required(tmp_path):
    g = _context(tmp_path, "((A:1,B:1)X:1,C:1)R;", sites=1)
    (tmp_path / "input.state").write_text(HEADER + "R\t1\tAAA\t1\t0\t0\n")
    with pytest.raises(ValueError, match="missing from .state file: X"):
        _stream(g, [0])


@pytest.mark.parametrize("extra", ["", "Other\t1\tAAA\t1\t0\t0\nR\t1\tAAA\t1\t0\t0\n"])
def test_optional_root_absent_or_unmapped_node_uses_fallback(tmp_path, extra):
    g = _context(tmp_path, "((A:1,B:1)X:1,C:1)R;", sites=1)
    (tmp_path / "input.state").write_text(HEADER + "X\t1\tAAC\t0\t1\t0\n" + extra)
    with pytest.raises(main_inspect._FastStatePlotBypassUnavailable):
        _stream(g, [0])


def test_standard_loader_ignores_unselected_nodes_and_returns_loaded_names(tmp_path):
    path = tmp_path / "input.state"
    path.write_text(HEADER + "Other\tbad\tAAA\t-1\t2\t0\n001\t1\t???\t0\t1\t0\n")
    tensor = np.ones((2, 1, 3), dtype=np.float32)
    loaded = parser_iqtree._load_internal_state_rows_one_pass(
        tensor, path, ["p_AAA", "p_AAC", "p_AAG"], 1, {"001": 1}, {"001", "NA"}, {"001"}, np.float32
    )
    assert loaded == {"001"}
    np.testing.assert_array_equal(tensor, [[[1, 1, 1]], [[0, 0, 0]]])
