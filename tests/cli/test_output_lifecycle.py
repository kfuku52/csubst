"""Exercise output ownership and finalization through the real CLI."""

import csv
import json
import os
from pathlib import Path
import urllib.request

import pytest
import requests

from cli_runner import run_csubst
from pymol_fakes import import_parser_pymol_with_fake_pymol


@pytest.fixture
def tiny_fit(tmp_path):
    """Six tips and two codons suffice for real CLI output-lifecycle checks."""
    args, ids = write_sites_test_fit(
        tmp_path, '((A:0.1,B:0.1)X:0.1,((C:0.1,D:0.1)Y:0.1,(E:0.1,F:0.1)Z:0.1)W:0.1)R;', {'A', 'C', 'E'},
    )
    return args, ','.join(str(ids[name]) for name in 'AC')


def write_sites_test_fit(tmp_path, newick, derived_tips, derived_ancestors=()):
    import numpy as np
    from csubst import ete, main_simulate, tree

    phylogeny = tree.add_numerical_node_labels(ete.PhyloNode(newick, format=1))
    alignment = tmp_path / 'alignment.fa'
    alignment.write_text(''.join(
        '>{}\n{}\n'.format(node.name, 'GATAAG' if node.name in derived_tips else 'GCTAAA')
        for node in phylogeny.traverse() if ete.is_leaf(node)
    ))
    ancestors = tmp_path / 'ancestors.fa'
    ancestors.write_text(''.join(
        '>{}\n{}\n'.format(node.name, 'GATAAG' if node.name in derived_ancestors else 'GCTAAA')
        for node in phylogeny.traverse() if not ete.is_leaf(node)
    ))
    files = main_simulate.write_true_asr_bundle(
        dict(tree=phylogeny, eq_freq=np.full(61, 1 / 61), substitution_model='GY+F',
             genetic_code=1, background_omega=0.2, kappa=2.),
        str(ancestors), str(tmp_path / 'fit'),
    )
    # The synthetic fit has one uniform rate category, as reported by IQ-TREE.
    with open(files['iqtree'], 'a') as report:
        report.write('Model of rate heterogeneity: Uniform\n')
    args = ['--alignment_file', str(alignment), '--rooted_tree_file', files['treefile']]
    for option, key in [('state', 'state'), ('tree', 'treefile'), ('rate', 'rate'),
                        ('iqtree', 'iqtree'), ('log', 'log')]:
        args += ['--iqtree_' + option, files[key]]
    ids = {node.name: int(ete.get_prop(node, 'numerical_label')) for node in phylogeny.traverse()}
    return args, ids


@pytest.mark.parametrize("command", ["search", "scan"])
def test_trait_ctmc_calibration_through_cli(tmp_path, command):
    import pandas as pd

    molecular_tree = ("(((A:0.1,B:0.2)AB:0.2,(C:0.1,D:0.1)CD:0.1)X:0.1,"
                      "((E:0.1,F:0.1)EF:0.1,(G:0.1,H:0.1)GH:0.1)Y:0.1)R;")
    inputs, _ = write_sites_test_fit(tmp_path, molecular_tree, {"A", "B", "E"}, derived_ancestors={"AB"})
    foreground = tmp_path / "foreground.tsv"
    foreground.write_text("1\tA\n1\tB\n1\tE\n")
    timed = tmp_path / "time.nwk"
    timed.write_text("(((A:0.1,B:0.1)AB:1.9,(C:1.9,D:1.9)CD:0.1)X:1,"
                     "((E:1,F:1)EF:1,(G:1,H:1)GH:1)Y:1)R;")
    common = [command, *inputs, "--foreground", str(foreground), "--fg_trait_tree", str(timed),
              "--fg_trait_match_tip_count", "yes"]
    if command == "scan":
        opts = ["--scan_n_permutations", "3", "--scan_unit_mode", "stem",
                "--scan_min_event_pp", "0.1", "--scan_site_plot", "no"]
    else:
        opts = ["--fg_clade_permutation", "3", "--output_stat", "any2spe"]
    result = run_csubst([*common, *opts, "--outdir", "out"], tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "origins=2, positive tips=3/8" in result.stdout
    if command == "scan":
        manifest = json.loads((tmp_path / "out/csubst_scan_calibration.json").read_text())
        assert manifest["null"] == "fitted_binary_trait_ctmc"
        assert manifest["status"] == "conditional_trait_model"
        assert manifest["success_count"] == 3
    else:
        summary = pd.read_csv(tmp_path / "out/csubst_cb_stats.tsv", sep="\t")
        trials = summary[summary["clade_permutation_null"] == "fitted_binary_trait_ctmc"]
        assert trials["clade_permutation_trial_no"].tolist() == [1, 2, 3]
        assert "by fitted binary trait CTMC =" in result.stdout
    # Passing the molecular tree as the time tree must fail for either command.
    timed.write_text(molecular_tree)
    rejected = run_csubst([*common, *opts, "--outdir", "rejected"], tmp_path)
    assert rejected.returncode == 2, rejected.stderr + rejected.stdout
    assert "--fg_trait_tree requires an ultrametric time tree" in rejected.stderr + rejected.stdout


def test_sites_writes_long_branch_list_under_short_directory(tmp_path):
    tips = [f'T{i}' for i in range(128)]
    level = tips
    depth = 0
    while len(level) > 1:
        level = [f'({level[i]}:0.1,{level[i + 1]}:0.1)I{depth}_{i}' for i in range(0, len(level), 2)]
        depth += 1
    inputs, ids = write_sites_test_fit(tmp_path, level[0] + ';', tips[::2])
    selected = [str(i) for i in sorted(ids.values()) if 100 <= i <= 180]
    branch_ids = ','.join(selected)
    assert len(selected) == 81
    assert len('csubst.branch_id' + branch_ids) > 255
    result = run_csubst([
        'sites', *inputs, '--branch_id', branch_ids, '--site_state_plot', 'no', '--tree_site_plot', 'no',
    ], tmp_path)
    assert result.returncode == 0, result.stderr
    manifest, = (tmp_path / 'csubst_sites').glob('csubst.branch_id.sha256-*/csubst.outputs.tsv')
    with manifest.open() as handle:
        rows = {row['output_kind']: row for row in csv.DictReader(handle, delimiter='\t')}
    for kind in ('site_table_tsv', 'site_summary_pdf'):
        row = rows[kind]
        assert row['branch_ids'] == branch_ids
        assert row['branch_count'] == str(len(selected))
        assert (manifest.parent / row['output_file']).stat().st_size > 0


def doctor_inputs(tmp_path):
    alignment = tmp_path / 'input.fa'
    alignment.write_text('>A\nATGGCT\n>B\nATGGCC\n')
    tree = tmp_path / 'tree.nwk'
    tree.write_text('(A:0.1,B:0.1);')
    return ['doctor', '--alignment_file', str(alignment), '--rooted_tree_file', str(tree),
            '--outdir', str(tmp_path), '--check_iqtree_exe', 'no']


def test_search_pair_joint_changes_observed_counts_only(tmp_path, tiny_fit):
    import numpy as np
    import pandas as pd

    inputs, _ = tiny_fit
    base = ['search', *inputs, '--output_stat', 'any2spe', '--exclude_sister_pair', 'no', '--float_digit', '12']
    frames = {}
    for mode in ('separate', 'joint'):
        result = run_csubst([*base, '--pair_posterior', mode, '--outdir', mode], tmp_path)
        assert result.returncode == 0, result.stderr
        out = tmp_path / mode
        if mode == 'separate':
            log = (out / 'csubst.log').read_text()
            states = log.index('RAM for basic state arrays = 13.92 KiB (11 nodes x 2 codon sites, float64).')
            pruning = log.index('codon joint-endpoint pruning buffers: 21.14 KiB (1 fitted rate(s), '
                                'up to 2 sites per block).')
            assert states < log.index('Joint endpoint input:') < pruning
            assert 'branch-combination search (depends on arity, foreground and thresholds)' in log
        manifest = json.loads((out / 'csubst_endpoint_model.json').read_text())
        assert manifest['branch_combinations'] == {'separate': 'factorized_edge_scores',
                                                   'joint': 'joint_observed_any2spe'}[mode]
        assert json.loads((out / 'csubst_search_run.json').read_text())['status'] == 'complete'
        frames[mode] = pd.read_csv(out / 'csubst_cb_2.tsv', sep='\t')
    ids_and_expected = ['branch_id_1', 'branch_id_2', 'ECNany2spe', 'ECSany2spe']
    pd.testing.assert_frame_equal(frames['separate'][ids_and_expected], frames['joint'][ids_and_expected])
    assert not np.allclose(frames['separate']['OCSany2spe'], frames['joint']['OCSany2spe'])


def test_search_pair_joint_rejects_unavailable_combination_statistics(tmp_path, tiny_fit):
    inputs, _ = tiny_fit
    result = run_csubst(['search', *inputs, '--pair_posterior', 'joint'], tmp_path)
    assert result.returncode == 2
    assert '--pair_posterior joint requires --output_stat any2spe' in result.stderr


@pytest.mark.parametrize('command,program', [('sites', 'mmseqs'), ('search', 'blastp')])
def test_local_besthit_failure_never_submits_query(command, program, tiny_fit, tmp_path, monkeypatch):
    from csubst import cli

    import_parser_pymol_with_fake_pymol(monkeypatch, pdb_fasta='')
    network_attempts = []

    def reject_network(*args, **kwargs):
        network_attempts.append((args, kwargs))
        raise AssertionError('Unexpected network request during local search')

    monkeypatch.setattr(requests.Session, 'request', reject_network)
    monkeypatch.setattr(urllib.request, 'urlopen', reject_network)

    # Simulate a tool that echoes its input on failure.
    backend = tmp_path / program
    query_source = '"$2"' if program == 'mmseqs' else ''
    backend.write_text('#!/bin/sh\ncat {} > "$TEST_QUERY"\ncat "$TEST_QUERY" >&2\nexit 17\n'.format(query_source))
    backend.chmod(0o700)
    recorded_query = tmp_path / 'query.received'
    monkeypatch.setenv('TEST_QUERY', str(recorded_query))
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'pdb.dbtype').touch()
    inputs, branch_ids = tiny_fit
    if command == 'sites':
        besthit_args = ['--pdb', 'besthit', '--branch_id', branch_ids, '--database', 'pdb,alphafold']
    else:
        besthit_args = [
            '--epistasis_pdb', 'besthit', '--epistasis_database', 'alphafold,pdb',
            '--expectation_method', 'urn', '--asrv', 'sn', '--epistasis_beta', '0.5',
            '--epistasis_context_file', 'context.tsv', '--epistasis_context_source', 'test fixture',
        ]
    log = tmp_path / 'command.log'
    with pytest.raises(SystemExit) as exc:
        cli.main([command, *inputs, *besthit_args, '--outdir', str(tmp_path / 'out'), '--log_file', str(log),
                  '--database_search', 'local', '--mmseqs_db', 'pdb', '--blastp_db', 'swissprot'])
    assert exc.value.code == 2
    assert recorded_query.read_text() in {'>query\nDK\n', '>query\nAK\n'}
    assert network_attempts == []
    logged = log.read_text()
    assert 'Local {} failed (exit status 17)'.format(program) in logged
    assert '>query' not in logged


def test_sites_reuses_local_searches_for_identical_queries_only_within_a_run(tiny_fit, tmp_path, monkeypatch):
    from csubst import cli, ete, local_sequence_search, structure_resources, tree

    import_parser_pymol_with_fake_pymol(monkeypatch, pdb_fasta='')
    inputs, _ = tiny_fit
    phylogeny = tree.add_numerical_node_labels(ete.PhyloNode(Path(inputs[3]).read_text().strip(), format=1))
    ids = {node.name: ete.get_prop(node, 'numerical_label') for node in phylogeny.traverse() if ete.is_leaf(node)}
    combinations = tmp_path / 'branch_pairs.tsv'
    combinations.write_text('branch_id_1\tbranch_id_2\tis_fg\n' + ''.join(
        '{}\t{}\tyes\n'.format(ids[first], ids[second]) for first, second in ('AC', 'BC', 'CD')
    ))
    calls = []

    def run_mmseqs(sequence, *_):
        calls.append(('mmseqs', sequence))
        return []

    def run_blastp(sequence, *_):
        calls.append(('blastp', sequence))
        return ['P12345']

    def latest(accession, timeout):
        calls.append(('alphafold', accession))
        return 7, 'https://alphafold.ebi.ac.uk/files/example.pdb'

    def unavailable(*_):
        raise FileNotFoundError('Structure unavailable')

    monkeypatch.setattr(local_sequence_search, 'mmseqs_pdb_ids', run_mmseqs)
    monkeypatch.setattr(local_sequence_search, 'blastp_accessions', run_blastp)
    monkeypatch.setattr(structure_resources, 'get_latest_alphafold_model', latest)
    monkeypatch.setattr(structure_resources, '_download_url_bytes', unavailable)
    monkeypatch.chdir(tmp_path)
    args = [
        'sites', *inputs, '--branch_id', 'fg', '--cb_file', str(combinations), '--pdb', 'besthit',
        '--database_search', 'local', '--database', 'pdb,alphafold', '--mmseqs_db', 'pdb', '--blastp_db', 'swissprot',
        '--resource_cache_dir', str(tmp_path / 'cache'),
        '--site_summary_plot', 'no', '--site_state_plot', 'no', '--tree_site_plot', 'no',
    ]
    expected_calls = [('mmseqs', 'DK'), ('blastp', 'DK'), ('alphafold', 'P12345'), ('mmseqs', 'AK'), ('blastp', 'AK')]
    for run in range(2):
        outdir = tmp_path / f'out-{run}'
        cli.main([*args, '--outdir', str(outdir)])
        assert len(list(outdir.glob('csubst.branch_id*/csubst.tsv'))) == 3
        assert calls == expected_calls
        calls.clear()


@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
def test_doctor_output_cannot_overwrite_input(tmp_path, alias):
    args = doctor_inputs(tmp_path)
    source = tmp_path / 'input.fa'
    destination = tmp_path / 'csubst_doctor_summary.tsv'
    if alias == 'same':
        source.rename(destination)
        args[2] = str(destination)
        source = destination
    elif alias == 'symlink':
        destination.symlink_to(source)
    else:
        os.link(source, destination)
    original = source.read_bytes()
    result = run_csubst(args, tmp_path)
    assert result.returncode == 2
    assert source.read_bytes() == destination.read_bytes() == original
    assert 'must not overwrite input' in result.stderr
    assert not (tmp_path / 'csubst.log').exists()


@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
@pytest.mark.parametrize('parse_error', [False, True])
def test_log_output_collision_is_rejected_before_truncation(tmp_path, alias, parse_error):
    args = doctor_inputs(tmp_path)
    output = tmp_path / 'csubst_doctor_summary.json'
    output.write_text('{"previous": true}\n')
    log = output if alias == 'same' else tmp_path / 'alias.log'
    if alias == 'symlink':
        log.symlink_to(output)
    elif alias == 'hardlink':
        os.link(output, log)
    if parse_error:
        args[1:1] = ['--threads', 'invalid']
    result = run_csubst(args + ['--log_file', str(log)], tmp_path)
    assert result.returncode == 2
    assert json.loads(output.read_text()) == {'previous': True}
    assert 'must not overwrite log' in result.stderr


@pytest.mark.parametrize('fail', [False, True])
def test_manifest_matches_closed_log_even_on_failure(tmp_path, fail):
    args = doctor_inputs(tmp_path)
    if fail:
        args += ['--doctor_fail_level', 'warning']
    result = run_csubst(args, tmp_path)
    assert result.returncode == (2 if fail else 0)
    manifest = tmp_path / 'csubst_outputs.tsv'
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    for row in rows:
        assert int(row['file_size_bytes']) == Path(row['output_path']).stat().st_size
    log = (tmp_path / 'csubst.log').read_text()
    assert ('Doctor checks found issues' if fail else 'CSUBST end:') in log


def test_search_log_cannot_destroy_existing_table_before_archival(tmp_path):
    output = tmp_path / 'csubst_cb_3.tsv'
    output.write_text('previous results\n')
    result = run_csubst(['search', '--alignment_file', 'missing.fa',
                         '--rooted_tree_file', 'missing.nwk', '--outdir', str(tmp_path),
                         '--log_file', str(output)], tmp_path)
    assert result.returncode == 2
    assert output.read_text() == 'previous results\n'


@pytest.mark.parametrize('parse_error', [False, True])
def test_concurrent_search_preserves_active_log_and_record(tmp_path, parse_error):
    from csubst import output_run

    out = tmp_path / 'out'
    out.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(out, target_is_directory=True)
    log = out / 'csubst.log'
    log.write_text('first search log\n')
    args = ['search', '--alignment_file', 'missing.fa', '--rooted_tree_file', 'missing.nwk',
            '--outdir', str(alias)]
    if parse_error:
        args += ['--threads', 'invalid']
    with output_run.search_run({'outdir': str(out), 'output_prefix': 'csubst'}):
        record = out / 'csubst_search_run.json'
        original_record = record.read_bytes()
        result = run_csubst(args, tmp_path)
        assert result.returncode == 2
        assert 'search output lock' in result.stderr
        assert log.read_text() == 'first search log\n'
        assert record.read_bytes() == original_record
        assert not (out / '.csubst_search_history').exists()


@pytest.mark.parametrize('destination', [
    'tree.nwk', 'alignment.fa.gz', 'foreground.txt',
    'csubst_iqtree/alignment.fa.gz.10f9ebf3efb5f43b.state',
    'csubst_iqtree/alignment.fa.gz.10f9ebf3efb5f43b.state.csubst-manifest.json',
])
def test_dataset_log_cannot_collide_with_generated_output(tmp_path, destination):
    result = run_csubst(['--log_file', destination, 'dataset', '--name', 'PGK',
                         '--force', 'yes'], tmp_path)
    assert result.returncode == 2
    assert 'must not overwrite log' in result.stderr
    assert not (tmp_path / destination).exists()
    assert not (tmp_path / 'tree.nwk').exists()
    assert not (tmp_path / 'alignment.fa.gz').exists()


@pytest.mark.parametrize('alias', ['symlink', 'hardlink'])
def test_dataset_preserves_existing_output_when_log_aliases_it(tmp_path, alias):
    tree = tmp_path / 'tree.nwk'
    tree.write_text('(A:1,B:1);\n')
    log = tmp_path / 'alias.log'
    if alias == 'symlink':
        log.symlink_to(tree)
    else:
        os.link(tree, log)
    result = run_csubst(['--log_file', str(log), 'dataset', '--name', 'PGK',
                         '--force', 'yes'], tmp_path)
    assert result.returncode == 2
    assert 'must not overwrite log' in result.stderr
    assert tree.read_text() == '(A:1,B:1);\n'
    assert not (tmp_path / 'alignment.fa.gz').exists()


def test_dataset_parse_error_does_not_append_to_generated_tree(tmp_path):
    tree = tmp_path / 'tree.nwk'
    tree.write_text('(A:1,B:1);\n')
    result = run_csubst(['--log_file', 'tree.nwk', 'dataset', '--force', 'invalid'], tmp_path)
    assert result.returncode == 2
    assert tree.read_text() == '(A:1,B:1);\n'


def test_dataset_preflight_does_not_import_numerical_libraries(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPROFILEIMPORTTIME', '1')
    result = run_csubst(['--log_file', 'tree.nwk', 'dataset'], tmp_path)
    assert result.returncode == 2
    assert 'must not overwrite log' in result.stderr
    imports = {line.rsplit('|', 1)[-1].strip().split('.')[0]
               for line in result.stderr.splitlines() if line.startswith('import time:')}
    assert not imports.intersection({'numpy', 'scipy'})


@pytest.mark.slow
def test_sites_cli_preserves_untrimmed_cds_at_chimera_fasta_destination(tmp_path, tiny_fit):
    fit_args, branch_ids = tiny_fit
    source = tmp_path / 'sites' / ('csubst.branch_id' + branch_ids) / 'csubst_A.fasta'
    source.parent.mkdir(parents=True)
    source.write_text('>A\nGATAAG\n')
    original = source.read_bytes()
    result = run_csubst(['sites', *fit_args, '--branch_id', branch_ids,
                         '--outdir', 'sites', '--untrimmed_cds', str(source),
                         '--site_state_plot', 'no', '--site_summary_plot', 'no',
                         '--tree_site_plot', 'no'], tmp_path)
    assert result.returncode == 2
    assert 'must not overwrite input --untrimmed_cds' in result.stderr
    assert source.read_bytes() == original


@pytest.mark.slow
def test_search_rerun_archives_old_high_arity_and_reports_failure(tmp_path, tiny_fit):
    fit_args, _ = tiny_fit
    base = ['search', *fit_args,
            '--max_arity', '3', '--max_combination', '10', '--output_stat', 'any2spe']
    first = run_csubst(base + ['--cutoff_stat', 'OCNany2spe,0'], tmp_path)
    assert first.returncode == 0, first.stderr
    out = tmp_path / 'csubst_search'
    old = (out / 'csubst_cb_3.tsv').read_bytes()
    unrelated = out / 'notes.txt'
    unrelated.write_text('keep this file')
    second = run_csubst(base + ['--cutoff_stat', 'OCNany2spe,1000000000'], tmp_path)
    assert second.returncode == 0, second.stderr
    assert not (out / 'csubst_cb_3.tsv').exists()
    record = json.loads((out / 'csubst_search_run.json').read_text())
    assert record['status'] == 'complete'
    assert 'csubst_cb_2.tsv' in record['outputs']
    assert 'csubst_cb_3.tsv' not in record['outputs']
    archived = next(out / p for p in record['archived_outputs'] if p.endswith('csubst_cb_3.tsv'))
    assert archived.read_bytes() == old
    assert unrelated.read_text() == 'keep this file'
    failed = run_csubst(base + ['--alignment_file', 'missing.fa'], tmp_path)
    assert failed.returncode != 0
    record = json.loads((out / 'csubst_search_run.json').read_text())
    assert record['status'] == 'failed'
    assert not (out / 'csubst_cb_2.tsv').exists()
    assert unrelated.read_text() == 'keep this file'


def test_site_index_maximum_and_replay(tiny_fit, tmp_path):
    import pandas as pd

    inputs, _ = tiny_fit
    (tmp_path / 'fg.tsv').write_text('1\tA\n2\tC\n3\tE\n')
    args = ['search', *inputs, '--outdir', 'indexed', '--search_strategy', 'site_index',
            '--min_ocn_site_pp', '0.5', '--cutoff_stat', 'OCNany2spe,0.5|omegaCany2spe,0',
            '--foreground', 'fg.tsv', '--max_arity', '3', '--fg_clade_permutation', '34',
            '--substitution_posterior', 'marginal', '--site_index_resume', 'yes', '--random_seed', '63', '--b', 'no']
    out = tmp_path / 'indexed'
    result = run_csubst(args, tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    path = out / 'csubst_cb_max_k.tsv'
    winners = pd.read_csv(path, sep='\t')
    assert winners.draw.tolist() == list(range(35))
    assert winners.arity.iloc[0] == 3
    assert 0 in winners.arity.values
    stats = pd.read_csv(out / 'csubst_cb_stats.tsv', sep='\t').iloc[0]
    assert stats.p_max_k == pytest.approx((1 + stats.null_as_extreme) / 35, abs=.00005)
    assert path.name in json.loads((out / 'csubst_search_run.json').read_text())['outputs']
    before = path.read_bytes()
    replay = run_csubst(args, tmp_path)
    assert replay.returncode == 0, replay.stderr + replay.stdout
    assert 'Resuming site index after 35 configurations' in replay.stdout
    assert path.read_bytes() == before
    assert len(list((out / '.csubst_search_history').glob('*/csubst_cb_max_k.tsv'))) == 1
    checkpoint = out / 'csubst_site_index.json'
    original = checkpoint.read_bytes()
    failed = run_csubst([*args, '--min_ocn_site_pp', '.1'], tmp_path)
    assert failed.returncode != 0 and 'checkpoint' in failed.stderr
    assert checkpoint.read_bytes() == original


def test_site_index_all_branches_ignores_expansion_cap(tiny_fit, tmp_path):
    import pandas as pd

    inputs, pair = tiny_fit
    args = ['search', *inputs, '--substitution_posterior', 'marginal', '--outdir', 'indexed',
            '--search_strategy', 'site_index', '--min_ocn_site_pp', '0.5',
            '--cutoff_stat', 'OCNany2spe,0.5|omegaCany2spe,0',
            '--max_arity', '3', '--max_combination', '1', '--b', 'no']
    result = run_csubst(args, tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    out = tmp_path / 'indexed'
    stats = pd.read_table(out / 'csubst_cb_stats.tsv')
    assert stats.num_qualified.tolist() == [3, 1]
    cb = pd.read_table(out / 'csubst_cb_3.tsv')
    assert cb.trait.tolist() == ['all']
    assert cb.loc[0, ['branch_id_1', 'branch_id_2']].tolist() == list(map(int, pair.split(',')))
    assert cb.loc[0, 'cutoff_OCNany2spe'] == 1.


def test_site_index_include_descendants_and_exclude_same_lineage(tiny_fit, tmp_path):
    import pandas as pd

    inputs, pair = tiny_fit
    # A is below the AB stem. A and E belong to the same named lineage.
    (tmp_path / 'fg.tsv').write_text('1\tA\n1\tB\n1\tE\n2\tC\n')
    args = ['search', *inputs, '--substitution_posterior', 'marginal', '--outdir', 'indexed',
            '--search_strategy', 'site_index', '--min_ocn_site_pp', '0.5',
            '--cutoff_stat', 'OCNany2spe,0.5|omegaCany2spe,0', '--max_arity', '3', '--b', 'no',
            '--foreground', 'fg.tsv', '--fg_stem_only', 'no', '--fg_exclude_wg', 'yes',
            '--fg_clade_permutation', '5', '--random_seed', '63']
    result = run_csubst(args, tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    winners = pd.read_table(tmp_path / 'indexed/csubst_cb_max_k.tsv')
    assert len(winners) == 6
    assert winners.arity.iloc[0] == 2
    assert max(winners.arity) <= 2
    assert len(winners.stems.iloc[0].split(',')) == 3
    assert winners.branches.iloc[0] == pair
