"""Compressed Newick integration with fitted models, resume and scan replay."""

import gzip
import json
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from cli_runner import run_csubst
from csubst import ete, parser_iqtree, parser_misc, tree


@pytest.fixture
def fit_options(tmp_path, monkeypatch):
    """A gzip root and a separate, older, explicitly supplied fit."""
    monkeypatch.chdir(tmp_path)
    Path("input.fa").write_text(">A\nATG\n>B\nATG\n>C\nGCA\n>D\nGCA\n")
    Path("rooted.nwk.gz").write_bytes(gzip.compress(b"((A:1,B:1):1,(C:1,D:1):1)R;"))
    Path("old.treefile.GZ").write_bytes(gzip.compress(b"(A:7,B:8,(C:6,D:5)Old2:1)Old1;"))
    Path("old.iqtree").write_text("Model of substitution: ECMK07+F+R4\n"
                                  "Category Relative_rate Proportion\n"
                                  "1 0.4 0.25\n2 0.8 0.25\n3 1.2 0.25\n4 1.6 0.25\n")
    for ext in ("log", "state", "rate"):
        Path("old." + ext).write_text("old " + ext)
    return dict(alignment_file="input.fa", rooted_tree_file="rooted.nwk.gz",
                iqtree_model="ECMK07+F+R4", iqtree_treefile="old.treefile.GZ",
                iqtree_log="old.log", iqtree_iqtree="old.iqtree", iqtree_state="old.state",
                iqtree_rate="old.rate")


def _arguments(options):
    return [item for key, value in options.items() for item in ("--" + key, value)]


def _load_fit(g):
    return parser_misc.annotate_tree(parser_misc.generate_intermediate_files(tree.read_treefile(g)))


@pytest.mark.integration
@pytest.mark.parametrize("explicit_log", [False, True])
def test_inferred_refit_cannot_be_paired_with_an_older_gzip_tree(fit_options, monkeypatch, explicit_log):
    from csubst import cli, param

    parser = cli._build_parser(show_advanced=True)
    inferred = {k: fit_options[k] for k in ("alignment_file", "rooted_tree_file", "iqtree_model")}
    fits = ["First", "New"]

    def fit(command):
        root = Path(command[command.index("-te") + 1])
        assert root.name == "tree.nwk" and set(ete.get_leaf_names(tree.read_rooted_newick(root))) == set("ABCD")
        prefix = command[command.index("--prefix") + 1]
        label = fits.pop(0)
        Path(prefix + ".treefile").write_text(f"(A:2,B:3,(C:4,D:5){label}2:1){label}1;")
        Path(prefix + ".iqtree").write_text("Model of substitution: ECMK07+F+R4\n")
        for ext in ("log", "state", "rate"):
            Path(prefix + "." + ext).write_text(label)

    def load(**options):
        args = parser.parse_args(["search", *_arguments(dict(inferred, **options))])
        return _load_fit(param.get_global_parameters(args))

    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: None)
    monkeypatch.setattr(parser_iqtree, "_run_iqtree", fit)
    load()
    load(iqtree_redo="yes")
    result = load()
    assert not fits
    assert ete.get_common_ancestor(result["tree"], ["A", "B"]).name == "New1"
    assert {n.name: n.dist for n in ete.get_leaves(result["tree"])} == dict(A=2, B=3, C=4, D=5)
    state = Path(result["path_iqtree_state"])
    assert state.read_text() == "New"
    manifest = Path(str(state) + ".csubst-manifest.json")
    assert json.loads(manifest.read_text()) == parser_iqtree._build_iqtree_manifest_context(result)
    partial = {"iqtree_treefile": fit_options["iqtree_treefile"]}
    if explicit_log:
        partial["iqtree_log"] = result["path_iqtree_log"]
    with pytest.raises(ValueError, match="--iqtree_treefile"):
        load(**partial)
    assert state.read_text() == "New"


@pytest.mark.cli
@pytest.mark.parametrize("problem", ["partial", "truncated_partial", "missing", "redo", "mixed_report"])
def test_ambiguous_fit_fails_before_logging_or_refitting(fit_options, tmp_path, problem):
    from csubst import runtime

    previous = Path(runtime.infer_iqtree_output_prefix("input.fa", create_dir=True) + ".treefile")
    previous.write_text("(A:2,B:3,(C:4,D:5)New2:1)New1;")
    if problem in ("partial", "truncated_partial", "mixed_report"):
        for key in ("iqtree_log", "iqtree_state", "iqtree_rate"):
            del fit_options[key]
        if problem != "mixed_report":
            del fit_options["iqtree_iqtree"]
        if problem == "truncated_partial":
            path = Path(fit_options["iqtree_treefile"])
            path.write_bytes(path.read_bytes()[:-1])
    elif problem == "missing":
        Path("old.rate").unlink()
    else:
        fit_options["iqtree_redo"] = "yes"
    cmd = "benchmark" if problem == "mixed_report" else "search"
    result = run_csubst([cmd, *_arguments(fit_options), "--outdir", "new", "--log_file", str(previous)], tmp_path)
    assert result.returncode == 2
    assert "--iqtree_treefile" in result.stderr and "complete" in result.stderr
    assert not Path("new").exists() and list(previous.parent.iterdir()) == [previous]
    assert previous.read_text() == "(A:2,B:3,(C:4,D:5)New2:1)New1;"


@pytest.mark.parametrize("change", [dict(iqtree_redo=True), dict(iqtree_state="infer"), dict(iqtree_log="missing")])
def test_api_rejects_ambiguous_gzip_before_fit(fit_options, monkeypatch, change):
    g = dict(fit_options, infile_type="iqtree", iqtree_redo=False)
    g.update(change)
    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: pytest.fail("unexpected refit"))
    with pytest.raises(ValueError, match="--iqtree_treefile"):
        _load_fit(g)


@pytest.mark.integration
def test_benchmark_uses_one_complete_explicit_fit(fit_options, tmp_path, monkeypatch):
    from csubst import cli, endpoint_io, main_benchmark, param

    monkeypatch.setattr(parser_iqtree, "check_iqtree_dependency", lambda g: pytest.fail("unexpected refit"))
    args = cli._build_parser(show_advanced=True).parse_args(
        ["benchmark", *_arguments(fit_options), "--benchmark_expectation_methods", "codon_model,urn"])
    base = param.get_global_parameters(args)
    configs = main_benchmark._iter_benchmark_configs(base)
    assert len(configs) == 2
    for config in configs:
        g = _load_fit(main_benchmark._prepare_run_context(base, config, str(tmp_path / config["label"])))
        for ext in ("treefile", "log", "state", "rate", "iqtree"):
            assert g["path_iqtree_" + ext] == fit_options["iqtree_" + ext]
        assert ete.get_common_ancestor(g["tree"], ["A", "B"]).name == "Old1"
        assert {n.name: n.dist for n in ete.get_leaves(g["tree"])} == dict(A=7, B=8, C=6, D=5)
        rates, weights = endpoint_io.model_rates(parser_iqtree.read_iqtree(g, eq=False))
        assert list(rates) == [0.4, 0.8, 1.2, 1.6] and list(weights) == [0.25] * 4


def test_benchmark_does_not_retarget_companions_of_explicit_gzip_tree(fit_options):
    from csubst import main_benchmark, runtime

    Path("full.fa").symlink_to("input.fa")
    prefix = runtime.infer_iqtree_output_prefix("input.fa", create_dir=True)
    for ext in ("log", "state", "rate", "iqtree"):
        key = "iqtree_" + ext
        fit_options[key] = str(Path(fit_options[key]).rename(prefix + "." + ext))
    local = dict(fit_options, alignment_file="full.fa")
    result = main_benchmark._retarget_iqtree_paths_for_alignment_change(local, "input.fa")
    assert result == dict(fit_options, alignment_file="full.fa")


@pytest.mark.integration
def test_mixed_benchmark_rejects_gzip_fit_for_different_alignment(fit_options, tmp_path):
    from csubst import cli, main_benchmark, param

    alignment = Path("input.fa").read_text()
    Path("full.fa").write_text(alignment.replace("ATG", "GTT"))
    args = cli._build_parser(show_advanced=True).parse_args(
        ["benchmark", *_arguments(fit_options), "--full_cds_alignment_file", "full.fa",
         "--benchmark_nonsyn_recode_modes", "no,3di20", "--benchmark_sa_asr_modes", "direct"])
    base = param.get_global_parameters(args)
    regular, structural = main_benchmark._iter_benchmark_configs(base)
    normal = _load_fit(main_benchmark._prepare_run_context(base, regular, str(tmp_path / "regular")))
    assert normal["alignment_file"] == "input.fa"
    assert normal["path_iqtree_treefile"] == fit_options["iqtree_treefile"]
    with pytest.raises(ValueError, match="--iqtree_treefile.*--full_cds_alignment_file"):
        _load_fit(main_benchmark._prepare_run_context(base, structural, str(tmp_path / "structural")))


@pytest.mark.integration
@pytest.mark.parametrize("option", ["iqtree_treefile", "rooted_tree_file"])
def test_resume_uses_the_tree_bytes_read_for_annotation(fit_options, tmp_path, option):
    from csubst import indexed_search, runtime

    def read():
        return _load_fit(runtime.RunContext(dict(fit_options, infile_type="iqtree", iqtree_redo=False,
                                                 site_index_resume=True, outdir=str(tmp_path), output_prefix="test")))

    path = Path(fit_options[option])
    original = path.read_bytes()
    g = read()
    assert ete.get_common_ancestor(g["tree"], ["A", "B"]).name == "Old1"
    before = indexed_search._Checkpoint(g)
    path.unlink()
    os.mkfifo(path)
    assert indexed_search._Checkpoint(g).signature == before.signature
    path.unlink()
    changed = (b"(A:7,B:8,(C:6,D:5)Old1:1)Old2;" if option == "iqtree_treefile" else
               b"((A:1,B:1):3,(C:1,D:1):1)R;")
    path.write_bytes(gzip.compress(changed))
    indexed_search._Checkpoint(g).save()
    with pytest.raises(ValueError, match="different inputs"):
        indexed_search._Checkpoint(read())
    path.write_bytes(original)
    assert indexed_search._Checkpoint(read()).signature == before.signature


def test_resume_tree_hash_rejects_fifo_swap_before_open(tmp_path, monkeypatch):
    from csubst import indexed_search, runtime

    path = tmp_path / "tree.gz"
    path.write_bytes(gzip.compress(b"(A,B);"))
    original_open = os.open

    def swap(filename, flags):
        assert flags & os.O_NONBLOCK
        path.unlink()
        os.mkfifo(path)
        return original_open(filename, flags)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="file changed while opening"):
        indexed_search._signature(runtime.RunContext(dict(rooted_tree_file=path, site_index_resume=True)))


@pytest.mark.parametrize("ext", ["treefile", "state", "iqtree", "rate", "log"])
def test_resume_hashes_caller_supplied_fit_paths(fit_options, ext):
    from csubst import indexed_search, runtime

    key = "iqtree_" + ext
    g = runtime.RunContext(dict(fit_options, site_index_resume=True))
    g["path_" + key] = "generated." + ext
    Path(g["path_" + key]).touch()
    signature = indexed_search._signature(g)
    Path(g[key]).write_bytes(b"changed")
    assert indexed_search._signature(g) != signature


def _calibrate(g, newick):
    from csubst import scan_bootstrap

    model = dict(q=np.array([[-1., 1.], [1., -1.]]), pi=np.array([.5, .5]), topology=newick,
                 codons=np.array(["AAA", "AAC"]), sites=1, missing={tip: np.zeros(1, bool) for tip in "ABCD"})
    return scan_bootstrap.calibrate(g, pd.DataFrame({"score_rate_enrichment": [1.]}), model)


@pytest.mark.integration
@pytest.mark.parametrize("cli_capture", [True, False])
def test_bootstrap_stages_plain_newick_from_gzip_symlink(tmp_path, monkeypatch, cli_capture):
    from csubst import cli, scan_bootstrap

    monkeypatch.chdir(tmp_path)
    newick = "((A:0.12345678901234567,B:2):1,(C:1,D:1):1);"
    Path("payload").write_bytes(gzip.compress(newick.encode()))
    Path("tree.gz").symlink_to("payload")
    Path("fg.tsv").write_text("1\tA\n")
    parser = cli._build_parser(show_advanced=True)
    args = parser.parse_args(["scan", "--rooted_tree_file", "tree.gz", "--foreground", "fg.tsv",
                              "--scan_pvalue_calibration", "parametric_bootstrap", "--iqtree_model", "GY+F"])
    if cli_capture:
        options = scan_bootstrap.capture_options(args, parser)
        assert Path(options["rooted_tree_file"]) == tmp_path / "tree.gz"
    else:
        options = dict(rooted_tree_file=args.rooted_tree_file, foreground=args.foreground)
    monkeypatch.setattr(scan_bootstrap, "_simulate_sequences", lambda *args: [(tip, "ATG") for tip in "ABCD"])

    def check_child(command, *, cwd, **kwargs):
        child = parser.parse_args(command[3:])
        assert child.scan_pvalue_calibration == "none"
        assert child.iqtree_treefile == child.iqtree_state == "infer"
        assert Path(child.rooted_tree_file) == cwd / "input.nwk"
        assert Path(child.rooted_tree_file).read_text() == newick
        (cwd / "csubst_scan.tsv").write_text("score_rate_enrichment\n2.5\n")

    monkeypatch.setattr(scan_bootstrap.subprocess, "run", check_child)
    observed = tree.read_treefile(dict(rooted_tree_file="tree.gz", scan_cli_options=options,
                                      scan_pvalue_calibration="parametric_bootstrap", scan_n_permutations=2,
                                      scan_bootstrap_workers=2, threads=2, outdir=str(tmp_path)))
    Path("other").write_bytes(gzip.compress(b"((A:1,C:1):1,(B:1,D:1):1);"))
    Path("tree.gz").unlink()
    Path("tree.gz").symlink_to("other")
    assert _calibrate(observed, newick)["scan_bootstrap_success_count"].item() == 2
    assert [r["maximum_score"] for r in observed["scan_bootstrap_summary"]["replicates"]] == [2.5, 2.5]
    assert set(ete.get_leaf_names(ete.get_common_ancestor(observed["rooted_tree"], ["A", "B"]))) == {"A", "B"}


@pytest.mark.integration
@pytest.mark.parametrize("observed", [True, False])
def test_bootstrap_uncaptured_options_freeze_gzip_tree(tmp_path, monkeypatch, observed):
    from csubst import cli, scan_bootstrap

    monkeypatch.chdir(tmp_path)
    newick = "((A:0.12345678901234567,B:2):1,(C:1,D:1):1);"
    Path("payload").write_bytes(gzip.compress(newick.encode()))
    Path("other").write_bytes(gzip.compress(b"((A:1,C:1):1,(B:1,D:1):1);"))
    link = Path("tree.gz")
    link.symlink_to("payload")
    Path("fg.tsv").write_text("1\tA\n")
    options = dict(rooted_tree_file=str(link), foreground="fg.tsv")
    g = dict(**options, scan_cli_options=options, scan_pvalue_calibration="parametric_bootstrap",
             iqtree_model="GY+F", scan_n_permutations=2, outdir=str(tmp_path))
    parser = cli._build_parser(show_advanced=True)
    staged = []
    read = Mock(wraps=tree.read_newick_text)
    monkeypatch.setattr(tree, "read_newick_text", read)
    if observed:
        scan_bootstrap.validate_options(g)
        tree.read_treefile(g)
        assert set(ete.get_leaf_names(ete.get_common_ancestor(g["rooted_tree"], ["A", "B"]))) == {"A", "B"}

    def replay(command, *, cwd, **kwargs):
        child = parser.parse_args(command[3:])
        assert Path(child.rooted_tree_file) == cwd / "input.nwk"
        staged.append(Path(child.rooted_tree_file).read_text())
        if len(staged) == 1:
            link.unlink()
            link.symlink_to("other")
        (cwd / "csubst_scan.tsv").write_text("score_rate_enrichment\n2.5\n")

    monkeypatch.setattr(scan_bootstrap.subprocess, "run", replay)
    result = _calibrate(g, newick)
    assert result["scan_bootstrap_success_count"].item() == 2
    assert staged == [newick, newick]
    assert read.call_count == 1


def test_concurrent_standalone_replicates_share_first_read(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from csubst import scan_bootstrap as boot

    first, other = "((A,B),(C,D));", "((A,C),(B,D));"
    for name, text in [("first", first), ("other", other)]:
        (tmp_path / name).write_bytes(gzip.compress(text.encode()))
    link = tmp_path / "tree.gz"
    link.symlink_to("first")
    fg = tmp_path / "fg.tsv"
    fg.write_text("1\tA\n")
    options = dict(rooted_tree_file=str(link), foreground=str(fg))
    read = tree.read_newick_text
    paused, started, duplicate, resume = (Event() for _ in range(4))

    def pause(*args, **kwargs):
        value = read(*args, **kwargs)
        if paused.is_set():
            duplicate.set()
        else:
            paused.set()
            assert resume.wait(10)
        return value

    def child(command, *, cwd, **kwargs):
        (cwd / "csubst_scan.tsv").write_text("score_rate_enrichment\n2.5\n")

    def run(index):
        if index == 2:
            started.set()
        directory = tmp_path / str(index)
        boot.run_replicate(options, {}, directory, index, None)
        return (directory / "input.nwk").read_text()

    monkeypatch.setattr(tree, "read_newick_text", pause)
    monkeypatch.setattr(boot, "_simulate_sequences", lambda *args: [(tip, "ATG") for tip in "ABCD"])
    monkeypatch.setattr(boot.subprocess, "run", child)
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(run, 1)
        assert paused.wait(10)
        link.unlink()
        link.symlink_to("other")
        two = pool.submit(run, 2)
        assert started.wait(10)
        duplicate.wait(0.5)
        resume.set()
        assert [one.result(), two.result()] == [first, first]
    assert not duplicate.is_set()
    assert run(3) == other
    link.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="invalid gzip"):
        run(4)
    assert not (tmp_path / "4").exists()
    link.write_bytes(gzip.compress(first.encode()))
    assert run(5) == first
    assert options == dict(rooted_tree_file=str(link), foreground=str(fg))


@pytest.mark.parametrize("mode", ["cli", "api", "changed_path", "disabled"])
def test_independent_runs_reload_observed_and_child_trees(tmp_path, monkeypatch, mode):
    from csubst import cli, main_scan, scan_bootstrap as boot

    monkeypatch.chdir(tmp_path)
    Path("input.fa").write_text("".join(f">{tip}\nATG\n" for tip in "ABCD"))
    Path("fg.tsv").write_text("1\tA\n2\tC\n")
    options = dict(rooted_tree_file="tree.gz", alignment_file="input.fa", foreground="fg.tsv",
                   scan_pvalue_calibration="parametric_bootstrap", iqtree_model="GY+F")
    config = dict(options, scan_cli_options=options, scan_n_permutations=1, outdir=str(tmp_path))
    staged = []

    def replay(command, *, cwd, **kwargs):
        staged.append((cwd / "input.nwk").read_text())
        (cwd / "csubst_scan.tsv").write_text("score_rate_enrichment\n2.5\n")

    def scan(g):
        before = dict(g["scan_cli_options"])
        assert "_rooted_tree_newick" not in before
        tree.read_treefile(g)
        assert ete.get_leaf_names(g["rooted_tree"].children[0]) == list(pair)
        if g["scan_pvalue_calibration"] == "parametric_bootstrap":
            assert _calibrate(g, newick)["scan_bootstrap_success_count"].item() == 1
            assert staged == [newick]
            staged.clear()
        assert g["scan_cli_options"] == before

    monkeypatch.setattr(main_scan, "main_scan", scan)
    monkeypatch.setattr(boot, "subprocess", Mock(run=replay))
    for i, (pair, newick) in enumerate([("AB", "((A:1,B:2):3,(C:4,D:5):6);"),
                                        ("AC", "((A:2,C:3):4,(B:5,D:6):7);")]):
        if i and mode == "changed_path":
            config["rooted_tree_file"] = options["rooted_tree_file"] = "other.gz"
        if i and mode == "disabled":
            config["scan_pvalue_calibration"] = "none"
        Path(options["rooted_tree_file"]).write_bytes(gzip.compress(newick.encode()))
        if mode == "cli":
            cli.main(["scan", *_arguments(options), "--scan_n_permutations", "1", "--outdir", f"out{i}"])
        else:
            scan(config)
    assert "_rooted_tree_newick" not in options
    Path(options["rooted_tree_file"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="invalid gzip"):
        tree.read_treefile(config)
