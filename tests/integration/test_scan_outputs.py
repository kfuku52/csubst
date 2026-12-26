import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csubst import ete
from csubst import main_scan
from csubst import substitution_sparse
from csubst import substitution_scan
from csubst import tree


def _set_state(state, branch_id, site, state_id):
    state[int(branch_id), int(site), :] = 0.0
    state[int(branch_id), int(site), int(state_id)] = 1.0


def _toy_scan_context():
    tr = tree.add_numerical_node_labels(
        ete.PhyloNode("((A:1,B:1)X:1,(C:1,D:1)Y:1)R;", format=1)
    )
    labels = {node.name: int(ete.get_prop(node, "numerical_label")) for node in tr.traverse()}
    num_node = max(labels.values()) + 1
    for node in tr.traverse():
        ete.set_prop(node, "SNdist", 0.25)
        ete.set_prop(node, "Ndist", 0.10)
    fg_leaf_names = {"trait": [["A"], ["C"]]}
    for i, names in enumerate(fg_leaf_names["trait"], start=1):
        name_set = set(names)
        for node in tr.traverse():
            node_leaf_names = set(ete.get_leaf_names(node))
            ete.add_features(
                node,
                **{"is_lineage_fg_trait_{}".format(i): node_leaf_names.issubset(name_set)},
            )
    for node in tr.traverse():
        ete.add_features(node, is_fg_trait=False)
    state_nsy = np.zeros((num_node, 1, 2), dtype=float)
    state_pep = np.zeros((num_node, 1, 2), dtype=float)
    for node_id in labels.values():
        _set_state(state_nsy, node_id, 0, 0)
        _set_state(state_pep, node_id, 0, 0)
    for name in ["A", "C"]:
        _set_state(state_nsy, labels[name], 0, 1)
        _set_state(state_pep, labels[name], 0, 1)
        ete.add_features(next(node for node in tr.traverse() if node.name == name), is_fg_trait=True)
    on_tensor = np.zeros((num_node, 1, 1, 2, 2), dtype=float)
    on_tensor[labels["A"], 0, 0, 0, 1] = 0.9
    on_tensor[labels["C"], 0, 0, 0, 1] = 0.8
    g = {
        "tree": tr,
        "fg_df": pd.DataFrame({"name": ["A", "C"], "trait": [1, 2]}),
        "fg_leaf_names": fg_leaf_names,
        "fg_ids": {"trait": np.array([labels["A"], labels["C"]], dtype=np.int64)},
        "fg_stem_only": True,
        "scan_sister_stem_only": True,
        "state_nsy": state_nsy,
        "state_pep": state_pep,
        "nonsyn_state_orders": np.array(["A", "K"], dtype=object),
        "amino_acid_orders": np.array(["A", "K"], dtype=object),
        "iqtree_rate_values": np.array([0.25], dtype=float),
        "float_tol": 1e-12,
        "nonsyn_recode": "no",
        "scan_match": "any2spe",
        "scan_min_event_pp": 0.5,
        "scan_min_support": "2",
        "scan_rate_length": "raw",
        "scan_rate_exposure": "state_aware",
        "scan_rate_event_mode": "posterior_sum",
        "scan_other_scope": "all",
        "scan_pvalue_calibration": "none",
        "scan_n_permutations": 0,
        "scan_permutation_seed": 1,
        "scan_permutation_sample_original": True,
        "scan_permutation_retry_sample_original": False,
        "min_clade_bin_count": 1,
    }
    return g, on_tensor


def test_scan_state_change_uses_alignment_site_coordinate():
    g, on_tensor = _toy_scan_context()
    g["site_index_alignment"] = np.array([9], dtype=np.int64)

    scan_df, _ = substitution_scan.scan_substitutions(g=g, ON_tensor=on_tensor)

    row = scan_df.iloc[0]
    assert row["site"] == 0
    assert row["codon_site_alignment"] == 10
    assert row["state_change"] == "10K"


def test_scan_substitutions_supports_sparse_substitution_tensor_end_to_end():
    g, on_tensor = _toy_scan_context()
    sparse_tensor = substitution_sparse.SparseSubstitutionTensor.from_dense(on_tensor)

    scan_df, units = substitution_scan.scan_substitutions(
        g=g,
        ON_tensor=sparse_tensor,
        rate_ON_tensor=sparse_tensor,
    )

    assert units.shape[0] == 2
    assert scan_df.shape[0] == 1
    assert scan_df.loc[scan_df["target_class"] == "fg", "target_event_count"].iloc[0] == pytest.approx(1.7)


@pytest.mark.parametrize("layout", ["w+", "r", "r+", "offset", "reversed", "stepped", "transpose", "fortran", "c"])
def test_scan_worker_memmap_round_trip(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    path = tmp_path / "source"
    root = np.memmap(path, dtype=">i4", mode="w+", offset=17, shape=(4, 6),
                     order="F" if layout == "fortran" else "C")
    root[:] = np.arange(root.size).reshape(root.shape)
    root.flush()
    value = {
        "offset": root[1:],
        "reversed": root[::-1],
        "stepped": root[:, ::2],
        "transpose": root.T,
    }.get(layout, root)
    if layout in ("r", "r+", "c"):
        value = np.memmap(path, dtype=root.dtype, mode=layout, offset=root.offset, shape=root.shape)
    if layout == "c":
        value[0, 0] = -10
    expected = np.array(value)
    owned = []
    try:
        packed = substitution_scan._pack_scan_array_for_worker(value, "test", owned, min_copy_bytes=0)
        reopened = substitution_scan._unpack_scan_tensor_for_worker(packed)
        np.testing.assert_array_equal(reopened, expected, strict=True)
        assert isinstance(reopened, np.memmap) and not reopened.flags.writeable
        if layout in ("w+", "r", "r+"):
            assert not owned
            assert Path(packed["filename"]) == path and packed["offset"] == 17
        else:
            assert [Path(p) for p in owned] == [Path(packed["filename"])]
            assert Path(packed["filename"]) != path
        assert root[0, 0] == 0
    finally:
        for copy in owned:
            copy.cleanup()
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("run_dir", [None, "borrowed/run"])
def test_scan_worker_copy_scratch_directory(tmp_path, monkeypatch, run_dir):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CSUBST_TMPDIR", "base")
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    if run_dir:
        monkeypatch.setenv("CSUBST_RUN_TMPDIR", run_dir)
    scratch = tmp_path / (run_dir or "base")
    values = np.arange(6).reshape(2, 3)
    owned = []
    try:
        packed = substitution_scan._pack_scan_array_for_worker(values, "test", owned, min_copy_bytes=0)
        copy, = owned
        assert Path(copy).parent == scratch
        assert Path(packed["filename"]) == Path(copy)
        assert os.environ.get("CSUBST_RUN_TMPDIR") == run_dir
        assert os.environ["CSUBST_TMPDIR"] == "base"
        if run_dir:
            assert not (tmp_path / "base").exists()
        monkeypatch.chdir(scratch)
        reopened = substitution_scan._unpack_scan_tensor_for_worker(packed)
        assert isinstance(reopened, np.memmap) and not reopened.flags.writeable
        np.testing.assert_array_equal(reopened, values, strict=True)
    finally:
        for copy in owned:
            copy.cleanup()
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("variable", ["CSUBST_TMPDIR", "CSUBST_RUN_TMPDIR"])
def test_scan_worker_copy_rejects_invalid_scratch(tmp_path, monkeypatch, variable):
    invalid = tmp_path / "file"
    invalid.write_bytes(b"keep")
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    monkeypatch.setenv("CSUBST_TMPDIR", str(tmp_path / "unused"))
    monkeypatch.setenv(variable, str(invalid))
    owned = []
    values = np.arange(6)
    pack = substitution_scan._pack_scan_array_for_worker
    assert pack(values, "small", owned) is values
    try:
        with pytest.raises(OSError):
            pack(values, "test", owned, min_copy_bytes=0)
        assert not owned
    finally:
        for copy in owned:
            copy.cleanup()
    assert invalid.read_bytes() == b"keep"
    assert not (tmp_path / "unused").exists()


def test_scan_worker_array_copy_threshold_and_passthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    owned = []
    pack = substitution_scan._pack_scan_array_for_worker
    sparse = substitution_sparse.SparseSubstitutionTensor.from_dense(np.zeros((2, 1, 1, 2, 2)))
    for value in (None, sparse, np.empty((2, 0)), np.array([("a",)], dtype=[("name", object)])):
        assert pack(value, "test", owned, min_copy_bytes=0) is value
    records = np.array([(3, 4.5)], dtype=[("id", ">i4"), ("weight", "f8")])
    assert pack(records, "small", owned) is records
    assert not owned and not list(tmp_path.iterdir())
    try:
        packed = pack(records, "records", owned, min_copy_bytes=records.nbytes)
        reopened = substitution_scan._unpack_scan_tensor_for_worker(packed)
        assert isinstance(reopened, np.memmap) and not reopened.flags.writeable
        np.testing.assert_array_equal(reopened, records, strict=True)
    finally:
        for copy in owned:
            copy.cleanup()


def test_scan_worker_partial_context_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    state = np.ones(1024 * 1024, dtype=np.uint8)
    static = {"q_context": {"endpoint_context": {"values": state}}}
    copyto = np.copyto

    def fail_second_copy(dst, src):
        if len(list(tmp_path.iterdir())) == 2:
            raise OSError("endpoint copy failed")
        copyto(dst, src)

    monkeypatch.setattr(np, "copyto", fail_second_copy)
    with pytest.raises(OSError, match="endpoint copy failed"):
        substitution_scan._pack_scan_worker_context({"state_nsy": state}, static)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["rate_copy", "worker"])
def test_scan_worker_cleanup_on_interrupt(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(tmp_path))
    g, events = _toy_scan_context()
    g.update(threads=2, scan_pvalue_calibration="candidate_fixed", scan_n_permutations=4)
    source = tmp_path / "state"
    state = g["state_nsy"]
    g["state_nsy"] = np.memmap(source, dtype=state.dtype, mode="w+", shape=state.shape)
    g["state_nsy"][:] = state
    rates = events.copy()
    copyto = np.copyto

    def interrupt_copy(dst, src, *args, **kwargs):
        if src is rates and isinstance(dst, np.memmap):
            raise KeyboardInterrupt("rate_copy")
        return copyto(dst, src, *args, **kwargs)

    def interrupt_worker(func, args, **kwargs):
        copies = list(tmp_path.glob("*.mmap"))
        assert len(copies) == 2
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"keep")
        replacement.replace(copies[0])
        raise KeyboardInterrupt("worker")

    if failure == "rate_copy":
        monkeypatch.setattr(np, "copyto", interrupt_copy)
    monkeypatch.setattr(substitution_scan.parallel, "run_starmap", interrupt_worker)
    with pytest.raises(KeyboardInterrupt, match=failure):
        substitution_scan.scan_substitutions(g, events, rate_ON_tensor=rates)
    assert source.read_bytes() == state.tobytes()
    remaining = [p.read_bytes() for p in tmp_path.iterdir() if p != source]
    assert remaining == ([b"keep"] if failure == "worker" else [])


def test_scan_worker_context_memmaps_large_state_arrays_and_drops_unused_states():
    state_nsy = np.ones((128, 128, 16), dtype=np.float64)
    state_cdn = np.ones((128, 128, 16), dtype=np.float64)
    g = {
        "state_nsy": state_nsy,
        "state_cdn": state_cdn,
        "state_pep": np.ones((128, 128, 16), dtype=np.float64),
        "state_nuc": np.ones((1,), dtype=np.float64),
        "scan_observed_state_nsy": state_nsy,
        "scan_observed_state_pep": state_nsy,
    }
    scan_static = {
        "q_context": {
            "q_matrix": None,
            "state_cdn": state_cdn,
            "codon_q_matrix": np.eye(16),
            "codon_state_ids": np.arange(16),
        },
        "observed_site_annotations": {"trait": pd.DataFrame({"site": [0]})},
    }

    worker_g, worker_static, owned_paths = substitution_scan._pack_scan_worker_context(
        g=g,
        scan_static=scan_static,
    )
    try:
        assert worker_g["state_nsy"]["__scan_memmap__"] is True
        assert worker_g["state_cdn"]["__scan_memmap__"] is True
        assert "state_pep" not in worker_g
        assert "state_nuc" not in worker_g
        assert "scan_observed_state_nsy" not in worker_g
        assert "scan_observed_state_pep" not in worker_g
        assert worker_static["observed_site_annotations"] == {}
        unpacked_g, unpacked_static = substitution_scan._unpack_scan_worker_context(
            g=worker_g,
            scan_static=worker_static,
        )
        assert isinstance(unpacked_g["state_nsy"], np.memmap)
        assert isinstance(unpacked_g["state_cdn"], np.memmap)
        assert unpacked_static["q_context"]["state_cdn"] is unpacked_g["state_cdn"]
        np.testing.assert_allclose(unpacked_g["state_nsy"], state_nsy)
        np.testing.assert_allclose(unpacked_g["state_cdn"], state_cdn)
    finally:
        for copy in owned_paths:
            copy.cleanup()


def test_scan_posterior_sum_uses_unthresholded_rate_tensor_when_called_tensor_is_thresholded():
    g, raw_tensor = _toy_scan_context()
    labels = {node.name: int(ete.get_prop(node, "numerical_label")) for node in g["tree"].traverse()}
    raw_tensor[labels["B"], 0, 0, 0, 1] = 0.2
    called_tensor = raw_tensor.copy()
    called_tensor[called_tensor < 0.5] = 0.0
    g["scan_rate_event_mode"] = "posterior_sum"

    scan_df, _ = substitution_scan.scan_substitutions(
        g=g,
        ON_tensor=called_tensor,
        rate_ON_tensor=raw_tensor,
    )

    assert scan_df.iloc[0]["target_event_count"] == pytest.approx(1.7)
    assert scan_df.iloc[0]["other_event_count"] == pytest.approx(0.2)


@pytest.mark.parametrize("calibration", ["none", "parametric_bootstrap"])
def test_scan_substitutions_handles_multiple_traits_and_stratified_qvalues(calibration):
    g, on_tensor = _toy_scan_context()
    g.update(scan_pvalue_calibration=calibration, scan_n_permutations=3)
    labels = {node.name: int(ete.get_prop(node, "numerical_label")) for node in g["tree"].traverse()}
    g["fg_df"]["trait2"] = [1, 2]
    g["fg_leaf_names"]["trait2"] = [["A"], ["C"]]
    g["fg_ids"]["trait2"] = np.array([labels["A"], labels["C"]], dtype=np.int64)
    for i, names in enumerate(g["fg_leaf_names"]["trait2"], start=1):
        name_set = set(names)
        for node in g["tree"].traverse():
            node_leaf_names = set(ete.get_leaf_names(node))
            ete.add_features(
                node,
                **{"is_lineage_fg_trait2_{}".format(i): node_leaf_names.issubset(name_set)},
            )
            ete.add_features(node, is_fg_trait2=node.name in {"A", "C"})

    scan_df, units = substitution_scan.scan_substitutions(g=g, ON_tensor=on_tensor)

    assert set(scan_df["trait"].tolist()) == {"trait", "trait2"}
    assert units.groupby("trait").size().to_dict() == {"trait": 2, "trait2": 2}
    assert scan_df.groupby("trait").size().to_dict() == {"trait": 1, "trait2": 1}
    q_cols = [
        "q_rate_enrichment_asymptotic_by_trait_match",
    ]
    for col in q_cols:
        assert col in scan_df.columns
        assert np.isfinite(scan_df[col].to_numpy(dtype=float)).all()
    assert np.allclose(
        scan_df["q_rate_enrichment_asymptotic_by_trait_match"].to_numpy(dtype=float),
        scan_df["p_rate_enrichment_asymptotic"].to_numpy(dtype=float),
    )


def test_bh_families_are_trait_by_match_and_do_not_pool_other_groups():
    frame = pd.DataFrame({'trait': ['A', 'A', 'A', 'B'],
                          'scan_match': ['any2spe', 'any2spe', 'spe2spe', 'any2spe'],
                          'p_rate_enrichment_asymptotic': [.01, .04, .03, .002],
                          'p_rate_enrichment_empirical': [.02, .08, .06, .004]})
    for label in ('asymptotic', 'empirical'):
        frame = substitution_scan._assign_grouped_qvalues(
            frame, 'q_' + label, ['trait', 'scan_match'], 'p_rate_enrichment_' + label,
        )
    frame = substitution_scan._annotate_inference(frame, {'scan_pvalue_calibration': 'none'})
    assert frame['q_asymptotic'].tolist() == pytest.approx([.02, .04, .03, .002])
    assert frame['q_empirical'].tolist() == pytest.approx([.04, .08, .06, .004])
    assert frame['scan_bh_family_size'].tolist() == [2, 2, 1, 1]
    assert frame['scan_bh_family_id'].nunique() == 3
    g, tensor = _toy_scan_context()
    output, _ = substitution_scan.scan_substitutions(g, tensor)
    assert set(c for c in output if c.startswith('q_')) == {
        'q_rate_enrichment_asymptotic_by_trait_match', 'q_rate_enrichment_empirical_by_trait_match',
    }


def test_score_tsv_precision_preserves_resampling_ties():
    values = np.array([2.123456789012345, 3.987654321098765])
    serialized = main_scan._prepare_scan_output_table(pd.DataFrame({'score_rate_enrichment': values}))
    assert np.array_equal(serialized['score_rate_enrichment'].astype(float), values)


def test_full_scan_reuses_static_atomic_events_across_permutations(monkeypatch):
    g, on_tensor = _toy_scan_context()
    g["scan_pvalue_calibration"] = "full_scan"
    g["scan_n_permutations"] = 4
    calls = []
    original = substitution_scan.extract_atomic_events

    def counting_extract(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(substitution_scan, "extract_atomic_events", counting_extract)

    substitution_scan.scan_substitutions(g=g, ON_tensor=on_tensor)

    assert len(calls) == 1


def test_prepare_scan_output_table_formats_p_q_and_resolution_scientifically():
    df = pd.DataFrame(
        {
            "target_event_count": [0.000002],
            "candidate_event_pp_sum": [0.000002],
            "p_rate_enrichment_asymptotic": [0.000002],
            "q_rate_enrichment_asymptotic_by_trait_match": [0.00015577],
            "p_rate_enrichment_empirical": [np.nan],
            "scan_pvalue_resolution": [1e-8],
        }
    )

    out = main_scan._prepare_scan_output_table(df)

    assert out.loc[0, "p_rate_enrichment_asymptotic"] == "2.000000e-06"
    assert out.loc[0, "q_rate_enrichment_asymptotic_by_trait_match"] == "1.557700e-04"
    assert out.loc[0, "p_rate_enrichment_empirical"] == ""
    assert out.loc[0, "scan_pvalue_resolution"] == "1.000000e-08"
    assert out.loc[0, "target_event_count"] == pytest.approx(0.000002)
    assert out.loc[0, "candidate_event_pp_sum"] == pytest.approx(0.000002)
