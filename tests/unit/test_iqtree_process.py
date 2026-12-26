import gzip
import os
from pathlib import Path
from unittest.mock import Mock
import zlib

import numpy as np
import pytest

from csubst import output_safety
from csubst import parser_iqtree
from csubst import structural_alphabet
from csubst import tree
from csubst import ete


def test_mask_missing_sites_nonbinary_internal_uses_all_child_groups():
    tr = tree.add_numerical_node_labels(ete.PhyloNode("((A:1,B:1,C:1)N1:1,D:1)R;", format=1))
    labels = {n.name: int(ete.get_prop(n, "numerical_label")) for n in tr.traverse() if n.name}
    state = np.zeros((len(list(tr.traverse())), 1, 1), dtype=float)
    # Only one child clade (C) and one sister clade (D) have data at this site.
    state[labels["C"], 0, 0] = 1.0
    state[labels["D"], 0, 0] = 1.0
    state[labels["N1"], 0, 0] = 1.0
    out = parser_iqtree.mask_missing_sites(state_tensor=state, tree=tr)
    assert out[labels["N1"], 0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["ancestral", "3di"])
@pytest.mark.parametrize("borrowed", [False, True], ids=["cwd", "run"])
@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_iqtree_nonzero_exit_preserves_existing_newick(tmp_path, monkeypatch, mode, borrowed, kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CSUBST_RUN_TMPDIR", raising=False)
    configured = tmp_path / "configured"
    monkeypatch.setenv("CSUBST_TMPDIR", str(configured))
    scratch = tmp_path / "borrowed" if borrowed else configured
    if borrowed:
        scratch.mkdir()
        monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(scratch))
    run_dir = os.environ.get("CSUBST_RUN_TMPDIR")
    name = "tmp.csubst.3di.nwk" if mode == "3di" else "tmp.csubst.nwk"
    legacy = (scratch if borrowed else tmp_path) / name
    target = tmp_path / "user.nwk" if kind == "symlink" else legacy
    target.write_bytes(b"original")
    if kind == "symlink":
        legacy.symlink_to(target)

    alignment_file = tmp_path / "toy.fa"
    alignment_file.write_text(">A\n0\n>B\n1\n" if mode == "3di" else ">A\nAAA\n>B\nAAA\n")
    rooted_tree = ete.PhyloNode("(A:1,B:1)R;", format=1)
    g = {
        "rooted_tree": rooted_tree,
        "alignment_file": str(alignment_file),
        "iqtree_exe": "iqtree2",
        "iqtree_model": "GY",
        "genetic_code": 1,
        "threads": 1,
    }

    seen = []

    def fail_fit(command):
        path = Path(command[command.index("-te") + 1])
        assert path.read_text().strip() == ete.write_tree(rooted_tree, format=1)
        assert os.environ.get("CSUBST_RUN_TMPDIR") == run_dir
        assert os.environ["CSUBST_TMPDIR"] == str(configured)
        seen.append(path)
        return 2

    monkeypatch.setattr(parser_iqtree.runtime, "run_subprocess_tee", fail_fit)
    with pytest.raises(AssertionError, match="exit code 2"):
        if mode == "3di":
            structural_alphabet._run_iqtree_direct_3di(g, str(alignment_file))
        else:
            parser_iqtree.run_iqtree_ancestral(g)
    assert target.read_bytes() == b"original"
    if kind == "symlink":
        assert legacy.readlink() == target
    path, = seen
    assert path.is_relative_to(scratch)
    assert not path.exists()
    assert set(scratch.iterdir()) == ({legacy} if borrowed else set())
    assert os.environ.get("CSUBST_RUN_TMPDIR") == run_dir
    assert os.environ["CSUBST_TMPDIR"] == str(configured)


@pytest.fixture
def borrowed_scratch(tmp_path, monkeypatch):
    scratch = tmp_path / "borrowed"
    scratch.mkdir()
    monkeypatch.setenv("CSUBST_RUN_TMPDIR", str(scratch))
    return scratch


def test_run_iqtree_ancestral_rejects_inconsistent_tree_without_force(tmp_path, monkeypatch, borrowed_scratch):
    alignment_file = tmp_path / "toy.fa"
    alignment_file.write_text(">A\nAAA\n>B\nAAA\n", encoding="utf-8")
    rooted_tree = ete.PhyloNode("(A:1,B:1)R;", format=1)
    g = {
        "rooted_tree": rooted_tree,
        "alignment_file": str(alignment_file),
        "iqtree_exe": "iqtree2",
        "iqtree_model": "GY",
        "genetic_code": 1,
        "threads": 1,
    }
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parser_iqtree.tree, "is_consistent_tree_and_aln", lambda g: False)

    run = Mock()
    monkeypatch.setattr(parser_iqtree.runtime, "run_subprocess_tee", run)
    with pytest.raises(ValueError, match="not consistent"):
        parser_iqtree.run_iqtree_ancestral(g, force_notree_run=False)
    run.assert_not_called()
    assert not list(borrowed_scratch.iterdir())
    assert not (tmp_path / "tmp.csubst.nwk").exists()


@pytest.mark.parametrize('calibration', ['none', 'parametric_bootstrap'])
@pytest.mark.parametrize('observation', ['marginal', 'joint', 'bridge'])
def test_scan_fit_passes_seed_and_retains_checkpoint_for_precise_models(tmp_path, monkeypatch, calibration, observation):
    monkeypatch.chdir(tmp_path)
    alignment = tmp_path/'input.fa'
    alignment.write_text('>A\nAAA\n>B\nAAC\n')
    g = dict(rooted_tree=ete.PhyloNode('(A:.1,B:.2)R;', format=1), alignment_file=str(alignment),
             iqtree_exe='iqtree2', iqtree_model='GY+F', genetic_code=1, threads=1,
             subcommand='scan', random_seed=5105, scan_pvalue_calibration=calibration, scan_observation=observation,
             iqtree_outdir=str(tmp_path/'iqtree'))
    created = []
    def fake_fit(command):
        assert command[command.index('-seed')+1] == '5105'
        assert '-v' in command
        checkpoint = Path(command[command.index('--prefix')+1] + '.ckp.gz')
        checkpoint.write_bytes(b'checkpoint fixture')
        created.append(checkpoint)
        return 0
    monkeypatch.setattr(parser_iqtree.runtime, 'run_subprocess_tee', fake_fit)
    monkeypatch.setattr(parser_iqtree, '_write_iqtree_manifest', lambda g: None)
    parser_iqtree.run_iqtree_ancestral(g)
    assert created[0].exists()  # GY sidecars are shared by every estimator and command.


@pytest.fixture
def direct_fit(tmp_path, monkeypatch):
    from csubst import cli, cli_io, runtime

    monkeypatch.chdir(tmp_path)
    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nAAA\n>B\nAAC\n')
    prefix = runtime.infer_iqtree_output_prefix(alignment, create_dir=True)
    argv = ['scan', '--alignment_file', str(alignment), '--iqtree_model', 'ECMK07+F+R4']
    parser = cli._build_parser()
    args = parser.parse_args(argv)
    g = dict(vars(args), rooted_tree=ete.PhyloNode('(A:.1,B:.2)R;', format=1), scan_observation='marginal')
    run = Mock(return_value=0)
    monkeypatch.setattr(runtime, 'run_subprocess_tee', run)
    return g, prefix, list(cli_io.input_paths(parser, args, argv)), run


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_iqtree_cleans_partial_newick_on_write_failure(direct_fit, borrowed_scratch, monkeypatch, error):
    g, _, _, run = direct_fit

    def fail_write(rooted_tree, outfile, add_numerical_label):
        Path(outfile).write_text("(A:")
        raise error("write failed")

    monkeypatch.setattr(tree, "write_tree", fail_write)
    with pytest.raises(error, match="write failed"):
        parser_iqtree.run_iqtree_ancestral(g)
    run.assert_not_called()
    assert not list(borrowed_scratch.iterdir())


def test_iqtree_cleans_newick_on_layout_failure(direct_fit, borrowed_scratch):
    g, _, _, run = direct_fit
    g["iqtree_outdir"] = ""
    with pytest.raises(ValueError, match="--iqtree_outdir"):
        parser_iqtree.run_iqtree_ancestral(g)
    run.assert_not_called()
    assert not list(borrowed_scratch.iterdir())


def test_iqtree_interrupted_child_leaves_outer_newick_readable(direct_fit, borrowed_scratch):
    g, _, _, run = direct_fit
    run.side_effect = KeyboardInterrupt("child interrupted")
    with tree.temporary_iqtree_newick(g["rooted_tree"]) as outer:
        with pytest.raises(KeyboardInterrupt, match="child interrupted"):
            parser_iqtree.run_iqtree_ancestral(g)
        command, = run.call_args.args
        inner = Path(command[command.index("-te") + 1])
        assert not inner.exists()
        assert Path(outer).read_text().strip() == ete.write_tree(g["rooted_tree"], format=1)
    assert not Path(outer).exists()
    assert not list(borrowed_scratch.iterdir())


@pytest.mark.parametrize('observation,calibration,retain', [
    ('marginal', 'none', False),
    ('marginal', 'parametric_bootstrap', True),
    ('joint', 'none', True),
    ('bridge', 'none', True),
])
def test_direct_fit_reuses_own_outputs_and_only_cleans_prefix_checkpoint(
        direct_fit, observation, calibration, retain):
    g, prefix, protected, run = direct_fit
    g.update(scan_observation=observation, scan_pvalue_calibration=calibration)
    input_checkpoint = Path(g['alignment_file'] + '.ckp.gz')
    input_checkpoint.write_bytes(b'unrelated')
    outputs = [Path(prefix + '.' + ext) for ext in parser_iqtree._FIT_EXTENSIONS]
    checkpoint = Path(prefix + '.ckp.gz')
    for path in (*outputs, checkpoint):
        path.write_bytes(b'previous')

    def fake_fit(command):
        assert command[command.index('--prefix') + 1] == prefix
        for path in (*outputs, checkpoint):
            path.write_bytes(b'new fit')
        return 0

    run.side_effect = fake_fit
    with output_safety.output_context(protected):
        parser_iqtree.run_iqtree_ancestral(g)
    command, = run.call_args.args
    assert not Path(command[command.index('-te') + 1]).exists()
    assert input_checkpoint.read_bytes() == b'unrelated'
    assert all(path.read_bytes() == b'new fit' for path in outputs)
    assert checkpoint.exists() == retain
    if retain:
        assert checkpoint.read_bytes() == b'new fit'


@pytest.mark.parametrize('ext', [*parser_iqtree._FIT_EXTENSIONS, 'ckp.gz'])
def test_direct_fit_rejects_cli_log_before_launch(direct_fit, ext):
    g, prefix, protected, run = direct_fit
    log = Path(prefix + '.' + ext)
    log.write_text('previous log')
    with output_safety.output_context([*protected, ('log --log_file', str(log))]):
        with pytest.raises(ValueError, match='Output must not overwrite log --log_file'):
            parser_iqtree.run_iqtree_ancestral(g)
    run.assert_not_called()
    assert log.read_text() == 'previous log'


def test_direct_fit_rejects_checkpoint_linked_to_foreground_before_launch(direct_fit, tmp_path):
    g, prefix, protected, run = direct_fit
    foreground = tmp_path / 'foreground.txt'
    foreground.write_text('protected')
    checkpoint = Path(prefix + '.ckp.gz')
    checkpoint.hardlink_to(foreground)
    with output_safety.output_context([*protected, ('input --foreground', str(foreground))]):
        with pytest.raises(ValueError, match='Output must not overwrite input --foreground'):
            parser_iqtree.run_iqtree_ancestral(g)
    run.assert_not_called()
    assert checkpoint.samefile(foreground)
    assert foreground.read_text() == 'protected'


@pytest.mark.parametrize('ext', ['state', 'ckp.gz'])
@pytest.mark.parametrize('kind', ['directory', 'symlink', 'dangling', 'hardlink'])
def test_direct_fit_rejects_unsafe_output_before_launch(direct_fit, tmp_path, borrowed_scratch, ext, kind):
    g, prefix, protected, run = direct_fit
    output = Path(prefix + '.' + ext)
    other = tmp_path / 'other'
    if kind == 'directory':
        output.mkdir()
    elif kind == 'hardlink':
        other.write_text('unrelated')
        output.hardlink_to(other)
    else:
        if kind == 'symlink':
            other.write_text('unrelated')
        output.symlink_to(other)
    with output_safety.output_context(protected):
        with pytest.raises(ValueError, match='not a regular file|hard-linked'):
            parser_iqtree.run_iqtree_ancestral(g)
    run.assert_not_called()
    assert not list(borrowed_scratch.iterdir())
    assert not (tmp_path / 'tmp.csubst.nwk').exists()


@pytest.mark.parametrize('model', ['GY+F', 'ECMK07_GY0K+F+R4'])
@pytest.mark.parametrize('collision', [None, 'foreground', 'log', 'other_manifest'])
def test_fit_can_only_replace_its_own_manifest(tmp_path, monkeypatch, model, collision):
    from csubst import cli, cli_io, iqtree_fit, resource_cache, runtime

    monkeypatch.chdir(tmp_path)
    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nAAA\n>B\nAAC\n')
    prefix = runtime.infer_iqtree_output_prefix(alignment, create_dir=True)
    manifest = Path(prefix + '.state.csubst-manifest.json')
    manifest.write_text('previous provenance')
    state = Path(prefix + '.state')
    state.write_text('previous state')
    argv = ['search', '--alignment_file', str(alignment), '--iqtree_model', model]
    log = tmp_path / 'run.log'
    if collision == 'foreground':
        (tmp_path / 'foreground.txt').hardlink_to(manifest)
        argv += ['--foreground', 'foreground.txt']
    elif collision == 'log':
        log.symlink_to(manifest)
    elif collision == 'other_manifest':
        argv += ['--full_cds_alignment_file', 'other.fa']
        other_prefix = runtime.infer_iqtree_output_prefix('other.fa')
        Path(other_prefix + '.state.csubst-manifest.json').hardlink_to(manifest)

    def fake_fit(command):
        target = command[command.index('--prefix') + 1]
        for ext in (*parser_iqtree._FIT_EXTENSIONS, 'ckp.gz'):
            Path(target + '.' + ext).write_text('new fit')
        return 0

    monkeypatch.setattr(runtime, 'run_subprocess_tee', fake_fit)
    monkeypatch.setattr(iqtree_fit, 'audit_hybrid_omega', lambda g: None)
    parser = cli._build_parser()
    args = parser.parse_args(argv)
    protected = list(cli_io.input_paths(parser, args, argv))
    protected.append(('log --log_file', str(log)))
    g = dict(vars(args), rooted_tree=ete.PhyloNode('(A:.1,B:.2)R;', format=1))
    with output_safety.output_context(protected):
        if collision is None:
            with pytest.raises(ValueError, match='input IQ-TREE provenance manifest'):
                resource_cache.atomic_write_text(manifest, 'unrelated output')
            parser_iqtree.run_iqtree_ancestral(g)
            assert parser_iqtree.is_iqtree_manifest_compatible(g) == (True, '')
            assert state.read_text() == 'new fit'
        else:
            with pytest.raises(ValueError, match='Output must not overwrite'):
                parser_iqtree.run_iqtree_ancestral(g)
            assert state.read_text() == 'previous state'
            # The atomic writer must also reject a collision at publication.
            with pytest.raises(ValueError, match='Output must not overwrite'):
                parser_iqtree._write_iqtree_manifest(g)
            assert manifest.read_text() == 'previous provenance'


def test_hybrid_omega_audit_reports_corrupt_checkpoint(tmp_path):
    from csubst import iqtree_fit

    checkpoint = tmp_path / 'fit.state.gz.ckp.gz'
    data = bytearray(gzip.compress(b'ModelCodon:\n omega: 0.5\n'))
    data[10] |= 0x06  # Reserved DEFLATE block type after the gzip header.
    checkpoint.write_bytes(data)
    with pytest.raises(ValueError) as exc:
        iqtree_fit.audit_hybrid_omega({'path_iqtree_state': str(tmp_path / 'fit.state.gz')})
    assert isinstance(exc.value.__cause__, zlib.error)
    assert str(exc.value) == f'Invalid gzip input {checkpoint}: {exc.value.__cause__}'


@pytest.mark.parametrize('retry_gain', [None, 0., 10.])
def test_guarded_fit_publishes_only_a_verified_improvement(tmp_path, monkeypatch, retry_gain):
    from csubst import iqtree_fit

    extensions = (*parser_iqtree._FIT_EXTENSIONS, 'ckp.gz')
    prefix = str(tmp_path / 'fit')
    paths = [Path(prefix + '.' + ext) for ext in extensions]
    manifest = Path(prefix + '.state.csubst-manifest.json')
    for path in (*paths, manifest):
        path.write_text('existing')
    initial = iqtree_fit.OmegaCheck(1, -100, -100, 5 if retry_gain is not None else -.1, .002)
    calls = []

    def fake_fit(command):
        calls.append(command)
        staged = command[command.index('--prefix') + 1]
        assert staged != prefix
        for ext in extensions:
            Path(staged + '.' + ext).write_text('retry' if '--inc-zero-freq' in command else 'initial')
        return 0

    def fake_audit(g, verify_refit=False):
        assert Path(g['path_iqtree_state']).read_text() == ('retry' if verify_refit else 'initial')
        if verify_refit:
            assert retry_gain is not None
            return iqtree_fit.OmegaCheck(.4, -100 + retry_gain, -100 + retry_gain, -.1, .002)
        return initial

    monkeypatch.setattr(parser_iqtree.runtime, 'run_subprocess_tee', fake_fit)
    monkeypatch.setattr(iqtree_fit, 'audit_hybrid_omega', fake_audit)
    monkeypatch.setattr(parser_iqtree, '_write_iqtree_manifest', lambda g: manifest.write_text('accepted'))
    if retry_gain is None or retry_gain > 0:
        parser_iqtree._run_guarded_hybrid({}, ['iqtree', '--prefix', prefix], prefix, None)
        assert all(path.read_text() == ('initial' if retry_gain is None else 'retry') for path in paths)
        assert manifest.read_text() == 'accepted'
    else:
        with pytest.raises(ValueError, match='optimization did not recover'):
            parser_iqtree._run_guarded_hybrid({}, ['iqtree', '--prefix', prefix], prefix, None)
        assert all(path.read_text() == 'existing' for path in (*paths, manifest))
    assert len(calls) == (1 if retry_gain is None else 2)
    if retry_gain is not None:
        assert calls[1][-3:] == ['--inc-zero-freq', '--min-freq', '0.0001']
    assert not list(tmp_path.glob('.csubst-iqtree-*'))
