import json
import os
from pathlib import Path

import pytest

from cli_runner import run_csubst


@pytest.mark.parametrize('input_option,alias,parse_error', [
    ('alignment_file', alias, error)
    for alias in ('same', 'symlink', 'hardlink')
    for error in (None, 'unknown', 'early_type_error')
] + [
    (option, 'same', None)
    for option in ('rooted_tree_file', 'foreground', 'iqtree_state')
])
def test_log_collision_preserves_inputs(tmp_path, input_option, alias, parse_error):
    source = tmp_path / 'input.dat'
    original = b'>A\nATGGCT\n>B\nATGGCC\n'
    source.write_bytes(original)
    log = source if alias == 'same' else tmp_path / 'alias.log'
    if alias == 'symlink':
        log.symlink_to(source)
    elif alias == 'hardlink':
        os.link(source, log)
    args = ['doctor', '--' + input_option, str(source), '--outdir', str(tmp_path / 'out'),
            '--log_file', str(log)]
    if parse_error == 'unknown':
        args.append('--does_not_exist')
    elif parse_error == 'early_type_error':
        args[1:1] = ['--threads', 'invalid']
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2
    assert source.read_bytes() == original
    assert log.read_bytes() == original
    assert '--log_file must not overwrite input' in result.stderr
    assert 'Traceback' not in result.stderr


def test_log_collision_protects_inferred_iqtree_input(tmp_path):
    from csubst.runtime import infer_iqtree_output_prefix

    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nATGGCT\n')
    iqtree_dir = tmp_path / 'iqtree'
    iqtree_dir.mkdir()
    state_path = infer_iqtree_output_prefix(str(alignment), str(iqtree_dir), base_dir=tmp_path) + '.state'
    state = Path(state_path)
    state.write_text('keep precomputed ancestral states\n')
    result = run_csubst(['doctor', '--alignment_file', str(alignment),
                         '--iqtree_outdir', str(iqtree_dir), '--log_file', str(state)], tmp_path)
    assert result.returncode == 2
    assert state.read_text() == 'keep precomputed ancestral states\n'
    assert '--log_file must not overwrite input --iqtree_state' in result.stderr


def test_log_collision_preserves_iqtree_checkpoint(tmp_path):
    state = tmp_path / 'input.state'
    checkpoint = state.with_suffix('.ckp.gz')
    checkpoint.write_bytes(b'precomputed checkpoint')
    log = tmp_path / 'alias.log'
    os.link(checkpoint, log)
    result = run_csubst(['search', '--iqtree_state', str(state), '--log_file', str(log)], tmp_path)
    assert result.returncode == 2
    assert checkpoint.read_bytes() == b'precomputed checkpoint'
    assert '--log_file must not overwrite input IQ-TREE checkpoint' in result.stderr


@pytest.mark.parametrize('option,suffix', [('blastp_db', '.00.psq'), ('mmseqs_db', '_h.index')])
def test_log_collision_preserves_local_database_sidecar(tmp_path, option, suffix):
    prefix = tmp_path / 'local database'
    source = Path(str(prefix) + suffix)
    source.write_bytes(b'local database input')
    if option == 'blastp_db':
        prefix = tmp_path / 'local alias'
        Path(str(prefix) + '.pal').write_text('DBLIST "local database.00"\n')
    log = tmp_path / 'log-alias'
    os.link(source, log)
    result = run_csubst(['sites', '--pdb', 'besthit', '--threads', 'invalid',
                         '--database_search', 'local', '--' + option, str(prefix), '--log_file', str(log)], tmp_path)
    assert result.returncode == 2
    assert source.read_bytes() == b'local database input'
    assert '--log_file must not overwrite input --' + option in result.stderr


@pytest.mark.parametrize('parse_error', [False, True])
def test_log_collision_preserves_scan_analytic_profile(tmp_path, parse_error):
    profile = tmp_path / 'profile.json'
    original = b'{"schema_version": 1, "endpoint_prior": "uniform"}\n'
    profile.write_bytes(original)
    args = ['scan', '--scan_analytic_profile', str(profile), '--log_file', str(profile)]
    if parse_error:
        args[1:1] = ['--threads', 'invalid']
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2
    assert profile.read_bytes() == original
    assert '--log_file must not overwrite input --scan_analytic_profile' in result.stderr


@pytest.mark.parametrize('parse_error', [False, True])
def test_simulate_log_collision_preserves_expected_omega(tmp_path, parse_error):
    table = tmp_path / 'sim_expected_omega.tsv'
    table.write_bytes(b'existing simulation expectations\n')
    log = tmp_path / 'output.log'
    os.link(table, log)
    args = ['simulate', '--outdir', str(tmp_path), '--output_prefix', 'sim',
            '--export_expected_omegaC', 'yes', '--log_file', str(log)]
    if parse_error:
        args[1:1] = ['--threads', 'invalid']
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2
    assert table.read_bytes() == b'existing simulation expectations\n'
    assert 'Output must not overwrite log --log_file' in result.stderr


@pytest.mark.parametrize('kind,force,message', [
    ('hardlink', 'yes', 'hard-linked'),
    ('hardlink', 'no', '--force yes'),
    ('file', None, '--force yes'),
    ('directory', 'yes', 'not a regular file'),
    ('symlink', 'yes', 'not a regular file'),
])
def test_dataset_rejects_existing_destination_before_logging(tmp_path, kind, force, message):
    log = tmp_path / 'run.log'
    log.write_bytes(b'previous log\n')
    tree = tmp_path / 'tree.nwk'
    other = tmp_path / 'other'
    if kind == 'directory':
        tree.mkdir()
    elif kind == 'symlink':
        tree.symlink_to(other)
    else:
        tree.write_bytes(b'original tree\n')
        if kind == 'hardlink':
            other.hardlink_to(tree)
    before = set(tmp_path.rglob('*'))
    args = ['--log_file', str(log), 'dataset', '--name', 'PGK']
    if force is not None:
        args += ['--force', force]
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr and tree.name in result.stderr
    assert 'Traceback' not in result.stderr
    assert log.read_bytes() == b'previous log\n'
    assert set(tmp_path.rglob('*')) == before
    if kind == 'directory':
        assert tree.is_dir()
    elif kind == 'symlink':
        assert tree.readlink() == other
    else:
        assert tree.read_bytes() == b'original tree\n'
        if kind == 'hardlink':
            assert tree.samefile(other)


@pytest.mark.parametrize('force', ['yes', 'invalid'])
def test_dataset_checks_log_alias_before_other_invalid_destinations(tmp_path, force):
    (tmp_path / 'alignment.fa.gz').mkdir()
    tree = tmp_path / 'tree.nwk'
    tree.write_bytes(b'original tree\n')
    log = tmp_path / 'run.log'
    log.hardlink_to(tree)
    result = run_csubst(['--log_file', str(log), 'dataset', '--force', force], tmp_path)
    assert result.returncode == 2
    assert 'Output must not overwrite log --log_file' in result.stderr
    assert 'Traceback' not in result.stderr
    assert tree.read_bytes() == log.read_bytes() == b'original tree\n'


def test_all_failed_benchmarks_exit_nonzero_and_keep_summary(tmp_path):
    result = run_csubst(['benchmark', '--alignment_file', 'missing.fa',
                         '--rooted_tree_file', 'missing.nwk'], tmp_path)
    assert result.returncode == 2
    summary = json.loads((tmp_path / 'csubst_benchmark/csubst_benchmark_summary.json').read_text())
    assert summary['counts'] == {'pass': 0, 'fail': 1}
    assert 'Benchmark failed' in result.stderr
