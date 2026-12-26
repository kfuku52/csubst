import gzip
import json
import os
import shutil
from pathlib import Path

import pytest

from cli_runner import run_csubst


@pytest.mark.parametrize('options,expected_exit', [
    ([], 2),
    (['--doctor_fail_level', 'never'], 0),
    (['--alignment_file=', '--doctor_fail_level', 'warning'], 2),
    (['--alignment_file', '  \t', '--doctor_fail_level', 'never',
      '--iqtree_state', 'fit.state', '--output_manifest', 'no'], 0),
])
def test_doctor_reports_missing_alignment(tmp_path, options, expected_exit):
    (tmp_path / 'tree.nwk').write_text('(A:1,B:1);')
    (tmp_path / 'fit.state').write_text('explicit states\n')
    result = run_csubst(['doctor', '--rooted_tree_file', 'tree.nwk', '--check_iqtree_exe', 'no',
                         *options], tmp_path)
    assert result.returncode == expected_exit, result.stderr
    outdir = tmp_path / 'csubst_doctor'
    assert (outdir / 'csubst_doctor_summary.tsv').is_file()
    assert (outdir / 'csubst_outputs.tsv').is_file() == ('--output_manifest' not in options)
    report = json.loads((outdir / 'csubst_doctor_summary.json').read_text())
    checks = {row['check_name']: row for row in report['rows']}
    assert report['counts']['fail'] == 1 and report['counts']['warn'] == 0
    assert checks['alignment_path']['status'] == 'fail'
    assert checks['alignment_path']['severity'] == 'error'
    assert 'Required alignment file' in checks['alignment_path']['message']
    assert checks['tree_rooted']['status'] == 'pass'
    assert checks['nonsyn_recode']['status'] == 'pass'
    assert checks['iqtree_exe_check']['status'] == 'skip'
    for suffix in ('treefile', 'state', 'rate', 'iqtree', 'log'):
        row = checks['iqtree_' + suffix]
        if suffix == 'state' and '--iqtree_state' in options:
            assert row['status'] == 'pass' and row['path'] == 'fit.state'
        else:
            assert (row['severity'], row['status'], row['path']) == ('info', 'skip', '')
            assert '--alignment_file' in row['message']
    if expected_exit:
        assert 'Doctor checks found issues: alignment_path:' in result.stderr
        assert ' | ' not in result.stderr
    else:
        assert 'Doctor checks found issues' not in result.stderr
    assert 'Traceback' not in result.stderr


def test_blank_alignment_still_fails_search_preflight(tmp_path):
    result = run_csubst(['search', '--alignment_file', '  ', '--outdir', 'out'], tmp_path)
    assert result.returncode == 2
    assert '--alignment_file should be non-empty to infer IQ-TREE outputs' in result.stderr
    assert not (tmp_path / 'out').exists()


@pytest.fixture
def reject_search(tmp_path, monkeypatch, capsys):
    from csubst import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, 'command_search', lambda args: pytest.fail('Search reached analysis'))

    def run(*options, command='search', parse_error=False):
        bad = ['--threads', 'invalid'] if parse_error else []
        with pytest.raises(SystemExit) as caught:
            cli.main([command, *bad, '--outdir', 'out', *options])
        stderr = capsys.readouterr().err
        assert caught.value.code == 2 and 'Traceback' not in stderr
        if parse_error:
            assert 'argument --threads' in stderr
        return stderr

    return run


@pytest.mark.parametrize('log', [
    '.csubst-locks', '.csubst-locks/new/run.log', '.csubst_search_history',
    'csubst_cb_73.tsv/log', 'csubst_search_run.json/log', 'csubst_cb_max_k.tsv/log',
    '../alias/csubst_cbs.tsv/log',
])
def test_search_rejects_reserved_log_before_creating_directories(tmp_path, reject_search, log):
    (tmp_path / 'alias').symlink_to('out', target_is_directory=True)
    stderr = reject_search('--log_file', log)
    destination = log.removeprefix('../alias/').split('/')[0]
    assert '--log_file' in stderr and destination in stderr
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('parse_error', [False, True])
@pytest.mark.parametrize('log', ['.csubst_search_history/old/csubst_cb_2.tsv', '../alias/csubst_cb_2.tsv',
                                 '../OUT/.CSUBST_SEARCH_HISTORY/old/csubst_cb_2.tsv'])
def test_search_preserves_archived_log_target(tmp_path, reject_search, log, parse_error):
    archive = tmp_path / 'out/.csubst_search_history/old'
    archive.mkdir(parents=True)
    table = archive / 'csubst_cb_2.tsv'
    table.write_text('previous table')
    (tmp_path / 'alias').symlink_to(archive, target_is_directory=True)
    # Supply the alias explicitly on case-sensitive filesystems.
    if not (tmp_path / 'OUT').exists():
        (tmp_path / 'OUT').symlink_to('out', target_is_directory=True)
        (tmp_path / 'out/.CSUBST_SEARCH_HISTORY').symlink_to(archive.parent, target_is_directory=True)
    stderr = reject_search('--log_file=' + log, command='analyze', parse_error=parse_error)
    assert '--log_file' in stderr and '.csubst_search_history' in stderr.lower()
    assert table.read_text() == 'previous table'
    assert not (tmp_path / 'out/.csubst-locks').exists()


@pytest.mark.parametrize('name,kind', [
    ('cb_1234.tsv', 'directory'), ('bs.tsv', 'symlink'), ('cb_stats.tsv', 'fifo'),
    ('search_run.json', 'directory'), ('search_run.json', 'symlink'),
    ('.csubst_search_history', 'file'), ('.csubst_search_history', 'symlink'),
])
@pytest.mark.parametrize('parse_error', [False, True])
def test_search_invalid_rerun_preserves_log(tmp_path, reject_search, name, kind, parse_error):
    out = tmp_path / 'out'
    out.mkdir()
    prefix = 'r.[1]+'
    log = out / (prefix + '.log')
    log.write_text('prior log')
    table = out / (prefix + '_b.tsv')
    table.write_text('prior table')
    target = out / (name if name.startswith('.') else prefix + '_' + name)
    if kind == 'symlink':
        target.symlink_to(tmp_path / 'outside/missing')
    elif kind == 'directory':
        target.mkdir()
    elif kind == 'fifo':
        os.mkfifo(target)
    else:
        target.write_text('keep')
    before = set(tmp_path.rglob('*'))
    stderr = reject_search('--output_prefix', prefix, parse_error=parse_error)
    assert str(target) in stderr
    assert set(tmp_path.rglob('*')) == before
    assert log.read_text() == 'prior log' and table.read_text() == 'prior table'


def test_search_parse_error_does_not_append_to_fallback_log(tmp_path, reject_search):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out/csubst_cb_73.tsv').write_text('previous table')
    fallback = tmp_path / 'csubst.log'
    fallback.write_text('prior log')
    stderr = reject_search('--log_file', 'csubst_cb_73.tsv/run.log', parse_error=True)
    assert '--log_file' in stderr and 'csubst_cb_73.tsv' in stderr
    assert fallback.read_text() == 'prior log'


@pytest.mark.parametrize('option,label', [('log_file', 'log'), ('alignment_file', 'input')])
def test_search_alias_precedes_invalid_rerun_target(tmp_path, reject_search, option, label):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'csubst_cb_3.tsv').symlink_to('csubst_cb_3.tsv')
    table = out / 'csubst_s.tsv'
    table.write_text('prior table')
    alias = tmp_path / 'alias'
    alias.hardlink_to(table)
    stderr = reject_search('--' + option, str(alias))
    assert f'Output must not overwrite {label} --{option}' in stderr
    assert table.read_text() == 'prior table'


def test_search_parse_error_appends_to_unrelated_nested_log(tmp_path):
    log = tmp_path / 'out/logs/.csubst-locks/run.log'
    log.parent.mkdir(parents=True)
    log.write_text('prior log\n')
    result = run_csubst(['search', '--threads', 'invalid', '--outdir', 'out',
                         '--log_file', 'logs/.csubst-locks/run.log'], tmp_path)
    assert result.returncode == 2 and 'Traceback' not in result.stderr
    assert log.read_text() == 'prior log\n' + result.stderr


@pytest.mark.parametrize('cache,damage', [
    ('cached', 'truncated'), ('cached', 'header'), ('cached', 'deflate'), ('cached', 'crc'),
    ('missing', 'deflate'), ('redo', 'crc'),
])
def test_inspect_rejects_corrupt_gzip_before_iqtree(tmp_path, cache, damage):
    from csubst.runtime import infer_iqtree_output_prefix

    alignment = tmp_path / 'alignment.fa.gz'
    data = bytearray(gzip.compress(b'>A\nATG\n>B\nGCT\n'))
    if damage == 'truncated':
        del data[-1:]
    elif damage == 'header':
        data[0] ^= 1
    elif damage == 'deflate':
        data[10] |= 0x06  # Reserved DEFLATE block type.
    else:
        data[-8] ^= 1
    alignment.write_bytes(data)
    (tmp_path / 'tree.nwk').write_text('(A:1,B:1);')
    fits = tmp_path / 'csubst_iqtree'
    if cache != 'missing':
        fits.mkdir()
        prefix = infer_iqtree_output_prefix(alignment, fits, base_dir=tmp_path)
        for ext in ('iqtree', 'log', 'rate', 'state', 'treefile', 'ckp.gz'):
            Path(prefix + '.' + ext).write_bytes(b'original fit\n')
        Path(prefix + '.state.csubst-manifest.json').write_text('{}')
    before = {p: p.read_bytes() for p in fits.glob('*')}
    args = ['inspect', '--alignment_file', alignment.name, '--rooted_tree_file', 'tree.nwk',
            '--iqtree_model', 'ECMK07+F+R4', '--iqtree_exe', './missing-iqtree']
    if cache == 'redo':
        args += ['--iqtree_redo', 'yes']
    result = run_csubst(args, tmp_path)

    assert result.returncode == 2, result.stderr
    assert alignment.name in result.stderr and 'gzip' in result.stderr.lower()
    assert 'Traceback' not in result.stderr
    assert 'iqtree PATH cannot be found' not in result.stderr
    assert 'will be regenerated' not in result.stdout
    assert 'Starting IQ-TREE' not in result.stdout
    assert {p: p.read_bytes() for p in fits.glob('*')} == before


@pytest.mark.parametrize('posterior,damage', [('joint', 'header'), ('marginal', 'truncated')])
def test_inspect_rejects_corrupt_gzip_state(tmp_path, posterior, damage):
    import csubst

    dataset = Path(csubst.__file__).parent / 'dataset'
    for name in ('alignment.fa', 'tree.nwk'):
        shutil.copyfile(dataset / ('PGK.' + name), tmp_path / name)
    state = tmp_path / 'fit.state.gz'
    if damage == 'header':
        state.write_bytes(b'not gzip')
    else:
        data = (dataset / 'PGK.alignment.fa.state').read_bytes()
        state.write_bytes(gzip.compress(data, compresslevel=1)[:-1])
    args = ['inspect', '--alignment_file', 'alignment.fa', '--rooted_tree_file', 'tree.nwk',
            '--substitution_posterior', posterior, '--plot_state_aa', '1',
            '--iqtree_state', state.name, '--iqtree_exe', './missing-iqtree']
    for suffix in ('iqtree', 'log', 'rate', 'treefile'):
        path = tmp_path / ('fit.' + suffix)
        shutil.copyfile(dataset / ('PGK.alignment.fa.' + suffix), path)
        args.extend(['--iqtree_' + suffix, path.name])
    result = run_csubst(args, tmp_path)

    assert result.returncode == 2, result.stderr
    assert state.name in result.stderr and 'gzip' in result.stderr.lower()
    assert 'Traceback' not in result.stderr
    assert 'Starting IQ-TREE' not in result.stdout


def test_inspect_rejects_shifted_iqtree_rate_rows(tmp_path):
    from csubst import genetic_code

    (tmp_path / 'alignment.fa').write_text('>A\nATGAAA\n>B\nGCTAAC\n>C\nGCTAAA\n')
    (tmp_path / 'tree.nwk').write_text('((A:1,B:1):1,C:1);')
    codons = [codon for aa, codon in genetic_code.get_codon_table(1) if aa != '*']
    fit = {
        'treefile': '(A:1,B:1,C:2)Node1;',
        'state': 'Node\tSite\tState\t' + '\t'.join('p_' + codon for codon in codons) + '\n',
        'iqtree': 'IQ-TREE version 3.0.1\nModel of substitution: GY+FQ\n',
        'log': 'IQ-TREE version 3.0.1\n',
        'rate': 'Site\tRate\tCat\tC_Rate\n1\t1\t3\t0.5\t9\n2\t2\t4\t1.3\t8\n',
    }
    args = ['inspect', '--alignment_file', 'alignment.fa', '--rooted_tree_file', 'tree.nwk',
            '--iqtree_exe', './missing-iqtree']
    for suffix, content in fit.items():
        path = tmp_path / ('fit.' + suffix)
        path.write_text(content)
        args.extend(['--iqtree_' + suffix, path.name])
    result = run_csubst(args, tmp_path)

    assert result.returncode == 2, result.stderr
    assert 'fit.rate' in result.stderr and 'expected 4 fields' in result.stderr
    assert 'Traceback' not in result.stderr
    assert 'Starting IQ-TREE' not in result.stdout
    assert {p.suffix[1:]: p.read_text() for p in tmp_path.glob('fit.*')} == fit


def test_doctor_protects_literal_whitespace_alignment_alias(tmp_path):
    source = tmp_path / '   '
    source.write_bytes(b'original input\n')
    log = tmp_path / 'alias.log'
    log.hardlink_to(source)
    result = run_csubst(['doctor', '--alignment_file', source.name, '--log_file', str(log),
                         '--check_iqtree_exe', 'no'], tmp_path)
    assert result.returncode == 2
    assert '--log_file must not overwrite input --alignment_file' in result.stderr
    assert source.read_bytes() == log.read_bytes() == b'original input\n'


@pytest.mark.parametrize('log_file', ['.', '..', '../../alias.log'])
def test_log_cannot_be_a_planned_output_directory(tmp_path, log_file):
    outdir = tmp_path / 'new' / 'output'
    if log_file == '../../alias.log':
        (tmp_path / 'alias.log').symlink_to(outdir.parent, target_is_directory=True)
    result = run_csubst(['doctor', '--outdir', 'new/output', '--log_file', log_file], tmp_path)
    assert result.returncode == 2, result.stderr
    assert f'--log_file must not be a directory: {(outdir / log_file).resolve()}' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not outdir.parent.exists()


@pytest.mark.parametrize('kind', ['directory', 'symlink', 'default'])
def test_log_cannot_be_an_existing_directory(tmp_path, kind):
    outdir = tmp_path / 'output'
    directory = outdir / 'csubst.log' if kind == 'default' else tmp_path / 'logs'
    directory.mkdir(parents=True)
    log = directory
    if kind == 'symlink':
        log = tmp_path / 'alias.log'
        log.symlink_to(directory, target_is_directory=True)
    args = ['doctor', '--outdir', str(outdir)]
    if kind != 'default':
        args += ['--log_file', str(log)]
    before = set(tmp_path.rglob('*'))
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2, result.stderr
    assert f'--log_file must not be a directory: {directory.resolve()}' in result.stderr
    assert 'Traceback' not in result.stderr
    assert set(tmp_path.rglob('*')) == before


def test_log_directory_preserves_parse_error(tmp_path):
    result = run_csubst(['doctor', '--threads', 'invalid', '--outdir', '.', '--log_file', '.'], tmp_path)
    assert result.returncode == 2
    assert 'argument --threads' in result.stderr
    assert f'--log_file must not be a directory: {tmp_path.resolve()}' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('log_file', ['logs/run.log', '../out', '../alias.log', os.devnull])
def test_doctor_accepts_non_directory_logs(tmp_path, log_file):
    (tmp_path / 'input.fa').write_text('>A\nATGGCT\n>B\nATGGCC\n')
    (tmp_path / 'tree.nwk').write_text('(A:0.1,B:0.1);')
    if log_file == '../alias.log':
        (tmp_path / 'target.log').touch()
        (tmp_path / 'alias.log').symlink_to('target.log')
    result = run_csubst(['doctor', '--alignment_file', 'input.fa', '--rooted_tree_file', 'tree.nwk',
                         '--check_iqtree_exe', 'no', '--outdir', 'output', '--log_file', log_file], tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'output/csubst_doctor_summary.json').is_file()
    if log_file != os.devnull:
        assert 'CSUBST end:' in (tmp_path / 'output' / log_file).read_text()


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


@pytest.mark.parametrize('extra_args', [[], ['--alignment_file', '  ']])
def test_log_collision_protects_inferred_iqtree_input(tmp_path, extra_args):
    from csubst.runtime import infer_iqtree_output_prefix

    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nATGGCT\n')
    iqtree_dir = tmp_path / 'iqtree'
    iqtree_dir.mkdir()
    state_path = infer_iqtree_output_prefix(str(alignment), str(iqtree_dir), base_dir=tmp_path) + '.state'
    state = Path(state_path)
    state.write_text('keep precomputed ancestral states\n')
    result = run_csubst(['doctor', '--alignment_file', str(alignment), *extra_args, '--check_iqtree_exe', 'no',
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


@pytest.mark.parametrize('companion', ['fit.ckp.gz', 'fit.state.csubst-manifest.json',
                                       'fit.state.gz.ckp.gz', 'fit.state.gz.csubst-manifest.json'])
def test_log_collision_preserves_gzip_state_companions(tmp_path, companion):
    (tmp_path / 'input.fa').write_text('>A\nATGGCT\n>B\nATGGCC\n')
    (tmp_path / 'tree.nwk').write_text('(A:0.1,B:0.1);')
    (tmp_path / 'fit.state.gz').write_bytes(gzip.compress(b'states\n'))
    log = tmp_path / companion
    log.write_bytes(b'previous fit\n')
    result = run_csubst(['doctor', '--alignment_file', 'input.fa', '--rooted_tree_file', 'tree.nwk',
                         '--check_iqtree_exe', 'no', '--iqtree_state', 'fit.state.gz',
                         '--log_file', str(log)], tmp_path)
    assert result.returncode == 2, result.stderr
    assert '--log_file must not overwrite input IQ-TREE' in result.stderr
    assert log.read_bytes() == b'previous fit\n'


@pytest.mark.parametrize('companion', ['fit.ckp.gz', 'fit.state.csubst-manifest.json'])
def test_parse_error_preserves_gzip_state_companion_alias(tmp_path, companion):
    source = tmp_path / companion
    source.write_bytes(b'previous fit\n')
    log = tmp_path / 'alias.log'
    log.symlink_to(source)
    result = run_csubst(['doctor', '--threads', 'invalid', '--iqtree_state=fit.state.Gz',
                         '--check_iqtree_exe', 'no', '--log_file', str(log)], tmp_path)
    assert result.returncode == 2
    assert 'argument --threads' in result.stderr
    assert '--log_file must not overwrite input IQ-TREE' in result.stderr
    assert source.read_bytes() == log.read_bytes() == b'previous fit\n'


@pytest.mark.parametrize('state_source', ['explicit', 'inferred'])
@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
@pytest.mark.parametrize('parse_error', [False, True])
def test_log_collision_preserves_iqtree_manifest(tmp_path, state_source, alias, parse_error):
    from csubst.runtime import infer_iqtree_output_prefix

    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nATGGCT\n>B\nATGGCC\n')
    tree = tmp_path / 'tree.nwk'
    tree.write_text('(A:0.1,B:0.1);')
    args = ['doctor', '--alignment_file', alignment.name, '--rooted_tree_file', tree.name,
            '--check_iqtree_exe', 'no']
    if state_source == 'explicit':
        state = tmp_path / 'custom.states'
        args.append('--iqtree_state=' + state.name)
    else:
        iqtree_dir = tmp_path / 'fits'
        iqtree_dir.mkdir()
        args += ['--iqtree_outdir', str(iqtree_dir)]
        state = Path(infer_iqtree_output_prefix(alignment, iqtree_dir, base_dir=tmp_path) + '.state')
    manifest = Path(str(state) + '.csubst-manifest.json')
    original = b'{"format": "csubst-iqtree-v2"}\n'
    manifest.write_bytes(original)
    log = manifest if alias == 'same' else tmp_path / 'alias.log'
    if alias == 'symlink':
        log.symlink_to(manifest)
    elif alias == 'hardlink':
        log.hardlink_to(manifest)
    if parse_error:
        args[1:1] = ['--threads', 'invalid']
    result = run_csubst([*args, '--log_file', str(log)], tmp_path)
    assert result.returncode == 2, result.stderr
    assert manifest.read_bytes() == log.read_bytes() == original
    assert '--log_file must not overwrite input IQ-TREE provenance manifest' in result.stderr
    if parse_error:
        assert 'argument --threads' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('alignment', ['input.fa', '   '])
@pytest.mark.parametrize('state', ['fit.state', 'fit.state.gZ'])
def test_doctor_output_cannot_overwrite_iqtree_manifest(tmp_path, alignment, state):
    (tmp_path / 'input.fa').write_text('>A\nATGGCT\n>B\nATGGCC\n')
    (tmp_path / 'tree.nwk').write_text('(A:0.1,B:0.1);')
    manifest = tmp_path / 'fit.state.csubst-manifest.json'
    manifest.write_bytes(b'previous provenance\n')
    summary = tmp_path / 'csubst_doctor_summary.json'
    summary.hardlink_to(manifest)
    result = run_csubst(['doctor', '--alignment_file', alignment, '--rooted_tree_file', 'tree.nwk',
                         '--check_iqtree_exe', 'no', '--iqtree_state', state, '--outdir', str(tmp_path)], tmp_path)
    assert result.returncode == 2
    assert 'Output must not overwrite input IQ-TREE provenance manifest' in result.stderr
    assert manifest.read_bytes() == summary.read_bytes() == b'previous provenance\n'
    assert not (tmp_path / 'csubst.log').exists()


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


@pytest.mark.parametrize('source,alias,tail', [
    ('summary', 'same', b''), ('summary', 'symlink', b''), ('summary', 'hardlink', b''),
    ('custom', 'hardlink', b''), ('manifest', 'same', b''),
    ('manifest', 'same', b'"unfinished'), ('custom', 'same', b'"unfinished'),
    ('custom', 'hardlink', b'bad\xff\n'), ('custom', 'hardlink', b'bad\x00\n'),
])
@pytest.mark.parametrize('error', [[], ['--unknown'], ['--benchmark_plot_format', 'invalid']])
def test_benchmark_plot_protects_discovered_inputs(tmp_path, source, alias, tail, error):
    work = tmp_path / 'work'
    work.mkdir()
    bench = tmp_path / 'bench' / 'nested'
    bench.mkdir(parents=True)
    summary = bench / 'a_benchmark_summary.tsv'
    summary.write_bytes(b'previous summary\n')
    custom = bench / 'a\t"quoted".tsv'
    custom.write_bytes(b'custom summary\n')
    manifest = bench / 'a_outputs.tsv'
    manifest.write_bytes(b'output_kind\toutput_file\toutput_path\n'
                         b'benchmark_summary_tsv\t"a\t""quoted"".tsv"\t/old/copy.tsv\n' + tail)
    path = {'summary': summary, 'custom': custom, 'manifest': manifest}[source]
    original = path.read_bytes()
    log = path if alias == 'same' else work / 'alias.log'
    if alias == 'symlink':
        log.symlink_to(path)
    elif alias == 'hardlink':
        log.hardlink_to(path)
    result = run_csubst(['benchmark-plot', *error, '--benchmark_dir=../bench',
                         '--log_file', str(log)], work)
    assert result.returncode == 2
    assert path.read_bytes() == log.read_bytes() == original
    assert '--log_file must not overwrite input' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('tail', ['', '"unfinished'])
def test_plot_parse_error_checks_manifest_fallback_before_appending(tmp_path, tail):
    bench = tmp_path / 'bench'
    bench.mkdir()
    report = tmp_path / 'plot_benchmark_plot_overview.png'
    report.write_bytes(b'previous figure\n')
    custom = tmp_path / 'custom.tsv'
    custom.hardlink_to(report)
    (bench / 'run_outputs.tsv').write_text(
        f'output_kind\toutput_file\toutput_path\nbenchmark_summary_tsv\tmissing.tsv\t{custom}\n{tail}'
    )
    log = tmp_path / 'plot.log'
    log.write_bytes(b'previous log\n')
    result = run_csubst(['benchmark-plot', '--benchmark_plot_format', 'bad',
                         '--benchmark_dir', 'bench', '--benchmark_plot_recursive=no',
                         '--outdir', '.', '--output_prefix', 'plot'], tmp_path)
    assert result.returncode == 2
    assert 'invalid choice' in result.stderr
    assert 'Output must not overwrite input' in result.stderr
    assert 'Traceback' not in result.stderr
    assert log.read_bytes() == b'previous log\n'
    assert report.read_bytes() == custom.read_bytes() == b'previous figure\n'


@pytest.mark.parametrize('suffix', [
    'benchmark_plot_runs.tsv', 'benchmark_plot_summary.tsv', 'benchmark_plot_summary.json',
    'benchmark_plot_overview.svg', 'outputs.tsv',
])
def test_benchmark_plot_checks_all_outputs_before_logging(tmp_path, monkeypatch, suffix):
    summary = tmp_path / 'sample_benchmark_summary.tsv'
    summary.write_bytes(b'preserve summary\n')
    manifest = tmp_path / 'sample_outputs.tsv'
    manifest.write_text('output_kind\toutput_file\nbenchmark_summary_tsv\t' + summary.name + '\n')
    if suffix != 'outputs.tsv':
        (tmp_path / ('sample_' + suffix)).hardlink_to(summary)
    (tmp_path / 'sample.log').write_bytes(b'previous log\n')
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setenv('PYTHONPROFILEIMPORTTIME', '1')
    result = run_csubst(['benchmark-plot', '--outdir', '.', '--output_prefix', 'sample',
                         '--benchmark_plot_format', 'svg'], tmp_path)
    assert result.returncode == 2
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert 'Output must not overwrite input' in result.stderr
    assert 'Traceback' not in result.stderr
    imports = {line.rsplit('|', 1)[-1].strip().split('.')[0]
               for line in result.stderr.splitlines() if line.startswith('import time:')}
    assert not imports.intersection({'numpy', 'pandas', 'scipy', 'matplotlib'})


@pytest.mark.parametrize('command', ['doctor', 'benchmark', 'benchmark-plot'])
@pytest.mark.parametrize('parse_error', [False, True])
def test_report_protected_from_log_before_type_errors(tmp_path, command, parse_error):
    stem = command.replace('-', '_')
    earlier = tmp_path / f'plot_{stem}_summary.tsv'
    if parse_error:
        earlier.mkdir()
    else:
        earlier.symlink_to(tmp_path, target_is_directory=True)
    report = tmp_path / f'plot_{stem}_summary.json'
    report.write_bytes(b'previous report\n')
    (tmp_path / 'alias.log').hardlink_to(report)
    args = [command]
    if command == 'benchmark-plot':
        # Keep the directory symlink distinct from the protected scan root.
        (tmp_path / 'inputs').mkdir()
        args += ['--benchmark_dir', 'inputs']
    option = '--benchmark_plot_format' if command == 'benchmark-plot' else '--threads'
    if parse_error:
        args += [option, 'invalid']
    result = run_csubst([*args, '--outdir', '.', '--output_prefix', 'plot',
                         '--log_file', 'alias.log'], tmp_path)
    assert result.returncode == 2
    if parse_error:
        assert f'argument {option}' in result.stderr
    assert report.read_bytes() == b'previous report\n'
    assert 'Output must not overwrite log --log_file' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('command,suffix', [
    ('doctor', 'doctor_summary.json'), ('benchmark', 'benchmark_summary.tsv'),
    ('benchmark-plot', 'benchmark_plot_overview.svg'), ('doctor', 'outputs.tsv'),
    ('benchmark', 'outputs.tsv'), ('benchmark-plot', 'outputs.tsv'),
])
@pytest.mark.parametrize('nested', [False, True])
def test_report_preflight_precedes_log_and_jobs(tmp_path, command, suffix, nested):
    report = tmp_path / ('test_' + suffix)
    log = tmp_path / 'test.log'
    log.write_text('prior log')
    if nested:
        log_name = report.name + '/logs/run.txt'
    else:
        log_name = log.name
        report.symlink_to('missing')
    args = ['--benchmark_plot_format', 'svg'] if command == 'benchmark-plot' else []
    before = set(tmp_path.iterdir())
    result = run_csubst([command, *args, '--outdir', '.', '--output_prefix', 'test',
                         '--log_file', log_name], tmp_path)
    assert result.returncode == 2, result.stderr
    assert report.name in result.stderr and 'Traceback' not in result.stderr
    assert ('--log_file' if nested else 'regular file') in result.stderr
    assert log.read_text() == 'prior log' and set(tmp_path.iterdir()) == before


@pytest.mark.parametrize('command', ['doctor', 'benchmark', 'benchmark-plot'])
def test_parse_error_with_log_under_existing_report_preserves_fallback_log(tmp_path, command):
    outdir = tmp_path / 'reports'
    outdir.mkdir()
    report = outdir / 'csubst_outputs.tsv'
    report.write_text('prior manifest')
    log = tmp_path / 'csubst.log'
    log.write_text('prior log')
    option = '--benchmark_plot_format' if command == 'benchmark-plot' else '--threads'
    result = run_csubst([command, option, 'invalid', '--outdir', 'reports',
                         '--log_file', report.name + '/log.txt'], tmp_path)
    assert result.returncode == 2
    assert f'argument {option}' in result.stderr and '--log_file' in result.stderr
    assert log.read_text() == 'prior log' and report.read_text() == 'prior manifest'
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('command', ['doctor', 'benchmark', 'benchmark-plot'])
def test_report_parse_error_ignores_disabled_manifest(tmp_path, command):
    (tmp_path / 'csubst_outputs.tsv').mkdir()
    option = '--benchmark_plot_format' if command == 'benchmark-plot' else '--threads'
    result = run_csubst([command, option, 'invalid', '--outdir', '.', '--output_manifest=no'], tmp_path)
    assert result.returncode == 2
    assert f'argument {option}' in (tmp_path / 'csubst.log').read_text()
    assert 'Traceback' not in result.stderr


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


@pytest.mark.parametrize('force', ['no', 'yes'])
@pytest.mark.parametrize('log,iqtree,conflict', [
    ('existing.log', 'tree.nwk/children', 'tree.nwk'),
    ('existing.log', '  alias/foreground.txt/children  ', 'foreground.txt'),
    ('alignment.fa.gz/nested.log', 'iq', 'alignment.fa.gz'),
    ('alias/tree.nwk/child/run.log', 'iq', 'tree.nwk'),
    ('normal', 'normal/dir', 'normal'),
    ('existing.log', 'alias/existing.log/dir', 'existing.log'),
    ('existing.log', 'blocked', 'blocked'),
    ('existing.log', 'alias/blocked/dir', 'blocked'),
])
def test_dataset_rejects_directory_conflicts_before_logging(tmp_path, log, iqtree, conflict, force):
    (tmp_path / 'alias').symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / 'existing.log').write_bytes(b'previous log\n')
    (tmp_path / 'blocked').write_bytes(b'keep')
    before = set(tmp_path.rglob('*'))
    result = run_csubst(['--log_file', log, 'dataset', '--iqtree_outdir', iqtree, '--force', force], tmp_path)
    assert result.returncode == 2, result.stderr
    assert conflict in result.stderr and 'Traceback' not in result.stderr
    assert (tmp_path / 'existing.log').read_bytes() == b'previous log\n'
    assert (tmp_path / 'blocked').read_bytes() == b'keep'
    assert set(tmp_path.rglob('*')) == before


def test_dataset_rejects_log_below_generated_manifest(tmp_path):
    from csubst import runtime

    iq = tmp_path / 'iq'
    iq.mkdir()
    (tmp_path / 'alias').symlink_to(iq, target_is_directory=True)
    prefix = runtime.infer_iqtree_output_prefix(tmp_path / 'alignment.fa.gz', iq, base_dir=tmp_path)
    manifest = Path(prefix + '.state.csubst-manifest.json')
    result = run_csubst(['--log_file', f'alias/{manifest.name}/run.log', 'dataset',
                         '--iqtree_outdir', 'iq', '--force', 'yes'], tmp_path)
    assert result.returncode == 2, result.stderr
    assert '--log_file' in result.stderr and manifest.name in result.stderr
    assert 'Traceback' not in result.stderr
    assert set(tmp_path.rglob('*')) == {iq, tmp_path / 'alias'}


@pytest.mark.parametrize('log,iqtree,message', [
    ('tree.nwk', 'alignment.fa.gz/dir', 'Output must not overwrite log --log_file'),
    ('alignment.fa.gz/log', 'tree.nwk', 'Output must not overwrite input --iqtree_outdir'),
    ('tree.nwk/dir', 'tree.nwk/dir', '--log_file must not overwrite input --iqtree_outdir'),
])
def test_dataset_exact_alias_precedes_directory_conflict(tmp_path, log, iqtree, message):
    result = run_csubst(['--log_file', log, 'dataset', '--iqtree_outdir', iqtree], tmp_path)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr and 'Traceback' not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('log', ['logs/run.log', 'alias/iq/logs/run.log'])
def test_dataset_allows_nested_log(tmp_path, log):
    (tmp_path / 'alias').symlink_to(tmp_path, target_is_directory=True)
    result = run_csubst([f'--log_file={log}', 'dataset', '--iqtree_outdir=iq'], tmp_path)
    assert result.returncode == 0, result.stderr
    assert 'CSUBST end:' in (tmp_path / log).read_text()
    assert (tmp_path / 'tree.nwk').is_file()
    assert len(list((tmp_path / 'iq').glob('*.state.csubst-manifest.json'))) == 1


def test_all_failed_benchmarks_exit_nonzero_and_keep_summary(tmp_path):
    result = run_csubst(['benchmark', '--alignment_file', 'missing.fa',
                         '--rooted_tree_file', 'missing.nwk'], tmp_path)
    assert result.returncode == 2
    summary = json.loads((tmp_path / 'csubst_benchmark/csubst_benchmark_summary.json').read_text())
    assert summary['counts'] == {'pass': 0, 'fail': 1}
    assert 'Benchmark failed' in result.stderr
