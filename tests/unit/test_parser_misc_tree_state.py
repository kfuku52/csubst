import numpy as np
import pytest

from csubst import parser_misc
from csubst import ete
from csubst import tree


def test_annotate_tree_handles_none_root_dist(tmp_path):
    rooted_tree_file = tmp_path / "toy_rooted.nwk"
    iqtree_tree_file = tmp_path / "toy_iqtree.treefile"
    rooted_tree_file.write_text("(A:1,B:1)R;\n", encoding="utf-8")
    iqtree_tree_file.write_text("(A:1,B:1)R;\n", encoding="utf-8")

    g = {
        "iqtree_treefile": str(iqtree_tree_file),
        "rooted_tree": ete.PhyloNode(rooted_tree_file.read_text(encoding="utf-8"), format=1),
    }
    out = parser_misc.annotate_tree(g)
    assert "tree" in out
    assert len(list(out["tree"].traverse())) == 3


def test_annotate_tree_parses_literal_newick_even_when_it_names_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    newick = "(A:1,B:1)literal;"
    (tmp_path / newick).write_text("(A:9,B:9)other;", encoding="utf-8")
    path = tmp_path / "selected.treefile"
    path.write_text(newick, encoding="utf-8")
    g = {"iqtree_treefile": str(path), "rooted_tree": ete.PhyloNode("(A:2,B:2)R;", format=1)}

    out = parser_misc.annotate_tree(g)

    assert {n.name: n.dist for n in ete.get_leaves(out["tree"])} == {"A": 1, "B": 1}


@pytest.mark.parametrize("contents, cause", [
    (None, FileNotFoundError),
    (b"\xff", UnicodeDecodeError),
    (b"", ete.NewickError),
    (b"(A:1,B:2;", ete.NewickError),
    (b"elsewhere.nwk", ete.NewickError),
])
def test_annotate_tree_reports_iqtree_input_errors(tmp_path, monkeypatch, contents, cause):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere.nwk").write_text("(A:9,B:9)other;", encoding="utf-8")
    path = tmp_path / "selected.treefile"
    if contents is not None:
        path.write_bytes(contents)
    g = {"iqtree_treefile": str(path), "rooted_tree": ete.PhyloNode("(A:1,B:1)R;", format=1)}

    with pytest.raises(ValueError, match="--iqtree_treefile") as error:
        parser_misc.annotate_tree(g, ignore_tree_inconsistency=True)

    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, cause)
    assert str(error.value.__cause__) in str(error.value)


def test_annotate_tree_reroots_trifurcating_iqtree_and_keeps_label(tmp_path):
    path = tmp_path / "selected.treefile"
    path.write_text("(A:1,B:2,C:6)Node1;", encoding="utf-8")
    rooted = ete.PhyloNode("((A:1,B:1):1,C:1)R;", format=1)

    out = parser_misc.annotate_tree({"iqtree_treefile": path, "rooted_tree": rooted})

    assert ete.get_common_ancestor(out["tree"], ["A", "B"]).name == "Node1"
    assert [n.dist for n in ete.get_children(out["tree"])] == [3, 3]


def test_annotate_tree_rejects_inconsistent_leaf_sets(tmp_path):
    rooted_tree_file = tmp_path / "toy_rooted.nwk"
    iqtree_tree_file = tmp_path / "toy_iqtree.treefile"
    rooted_tree_file.write_text("(A:1,B:1)R;\n", encoding="utf-8")
    iqtree_tree_file.write_text("(A:1,C:1)R;\n", encoding="utf-8")
    g = {
        "iqtree_treefile": str(iqtree_tree_file),
        "rooted_tree": ete.PhyloNode(rooted_tree_file.read_text(encoding="utf-8"), format=1),
    }
    with pytest.raises(ValueError, match="did not have identical leaves"):
        parser_misc.annotate_tree(g)


def test_resolve_state_loading_enables_selective_mode_with_targeted_cb_only():
    tr = tree.add_numerical_node_labels(ete.PhyloNode("((A:1,B:1)N1:1,C:1)R;", format=1))
    labels = {n.name: ete.get_prop(n, "numerical_label") for n in tr.traverse()}
    g = {
        "tree": tr,
        "num_node": len(list(tr.traverse())),
        "exhaustive_until": 1,
        "foreground": "dummy.tsv",
        "cb": True,
        "b": False,
        "s": False,
        "bs": False,
        "cs": False,
        "cbs": False,
        "plot_state_aa": False,
        "plot_state_codon": False,
        "fg_clade_permutation": 0,
        "target_ids": {"trait1": np.array([labels["N1"], labels["C"]], dtype=np.int64)},
    }
    out = parser_misc.resolve_state_loading(g)
    assert out["is_state_selective_loading"] is True
    np.testing.assert_array_equal(
        out["state_loaded_branch_ids"],
        np.array(sorted([labels["R"], labels["N1"], labels["C"]]), dtype=np.int64),
    )


def test_get_required_state_branch_ids_climbs_past_unnamed_internal_parent():
    tr = tree.add_numerical_node_labels(ete.PhyloNode("((A:1,(B:1,C:1):1)X:1,D:1)R;", format=1))
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tr.traverse() if n.name}
    target_node = next(n for n in tr.traverse() if n.name == "B")
    unnamed_parent = target_node.up
    assert unnamed_parent is not None
    assert unnamed_parent.name in ("", None)
    g = {
        "tree": tr,
        "target_ids": {"trait1": np.array([labels["B"]], dtype=np.int64)},
    }
    out = parser_misc._get_required_state_branch_ids(g)
    np.testing.assert_array_equal(
        out,
        np.array(
            sorted([labels["R"], labels["X"], labels["B"], int(ete.get_prop(unnamed_parent, "numerical_label"))]),
            dtype=np.int64,
        ),
    )


def test_resolve_state_loading_disables_selective_mode_when_full_tree_outputs_requested():
    tr = tree.add_numerical_node_labels(ete.PhyloNode("(A:1,B:1)R;", format=1))
    g = {
        "tree": tr,
        "num_node": len(list(tr.traverse())),
        "exhaustive_until": 1,
        "foreground": "dummy.tsv",
        "cb": True,
        "b": True,
        "s": False,
        "bs": False,
        "cs": False,
        "cbs": False,
        "plot_state_aa": False,
        "plot_state_codon": False,
        "fg_clade_permutation": 0,
        "target_ids": {"trait1": np.array([1], dtype=np.int64)},
    }
    out = parser_misc.resolve_state_loading(g)
    assert out["is_state_selective_loading"] is False
    assert out["state_loaded_branch_ids"] is None


@pytest.mark.parametrize('asrv', ['pool', 'sn', 'each', 'file_each'])
@pytest.mark.parametrize('training', ['all', 'background', '1'])
def test_empirical_asrv_loads_background_states_even_without_branch_outputs(asrv, training):
    tr = tree.add_numerical_node_labels(ete.PhyloNode('((A:1,B:1)X:1,C:1)R;', format=1))
    ids = {n.name: int(ete.get_prop(n, 'numerical_label')) for n in tr.traverse()}
    g = dict(tree=tr, num_node=5, exhaustive_until=1, foreground='fg.tsv', cb=True,
             target_ids={'trait': np.array([ids['A']])}, expectation_method='urn',
             asrv=asrv, asrv_training_branches=training)
    out = parser_misc.resolve_state_loading(g)
    assert out['state_loaded_branch_ids'] is None
    assert not out['is_state_selective_loading']


@pytest.mark.parametrize('options', [
    {'site_filter_report': True},
    {'drop_invariant_tip_sites': True, 'drop_invariant_tip_sites_mode': 'tip_invariant'},
    {'drop_invariant_tip_sites': True, 'drop_invariant_tip_sites_mode': 'zero_sub_mass'},
])
def test_site_audit_loads_all_tips_and_background_branches(options):
    tr = tree.add_numerical_node_labels(ete.PhyloNode('((A:1,B:1)X:1,C:1)R;', format=1))
    ids = {n.name: int(ete.get_prop(n, 'numerical_label')) for n in tr.traverse()}
    g = dict(tree=tr, num_node=5, exhaustive_until=1, foreground='fg.tsv', cb=True,
             target_ids={'trait': np.array([ids['A']])}, **options)
    out = parser_misc.resolve_state_loading(g)
    assert out['state_loaded_branch_ids'] is None
    assert not out['is_state_selective_loading']


@pytest.mark.parametrize('asrv', ['no', 'file'])
def test_fixed_site_weights_keep_foreground_only_loading(asrv):
    tr = tree.add_numerical_node_labels(ete.PhyloNode('((A:1,B:1)X:1,C:1)R;', format=1))
    ids = {n.name: int(ete.get_prop(n, 'numerical_label')) for n in tr.traverse()}
    g = dict(tree=tr, num_node=5, exhaustive_until=1, foreground='fg.tsv', cb=True,
             target_ids={'trait': np.array([ids['A']])}, expectation_method='urn', asrv=asrv)
    out = parser_misc.resolve_state_loading(g)
    assert out['is_state_selective_loading']
    assert ids['B'] not in out['state_loaded_branch_ids']


def test_annotate_tree_reports_conflicting_topology_with_identical_taxa(tmp_path):
    path = tmp_path / 'different.treefile'
    path.write_text('((A:1,C:1):1,(B:1,D:1):1);\n')
    g = dict(iqtree_treefile=str(path), rooted_tree=ete.PhyloNode('((A:1,B:1):1,(C:1,D:1):1);', format=1))
    with pytest.raises(ValueError, match='unrooted topologies'):
        parser_misc.annotate_tree(g)
