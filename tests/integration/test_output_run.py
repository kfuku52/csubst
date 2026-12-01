"""Search output ownership through direct and CLI-reserved entry points."""

import json
from pathlib import Path

import pytest

from csubst import output_run


@pytest.mark.parametrize('failure', ['second_table', 'new_record'])
def test_failed_rerun_setup_restores_previous_outputs(tmp_path, monkeypatch, failure):
    g = {'outdir': str(tmp_path), 'output_prefix': 'csubst'}
    tables = [tmp_path / 'csubst_b.tsv', tmp_path / 'csubst_cb_2.tsv']
    with output_run.search_run(g):
        for path in tables:
            path.write_text(path.name)
    record = tmp_path / 'csubst_search_run.json'
    previous = record.read_bytes()
    replace = output_run.os.replace

    def fail_at_destination(src, dst):
        moving_table = failure == 'second_table' and src == tables[0]
        publishing_record = failure == 'new_record' and Path(dst) == record and Path(src).parent == tmp_path
        if moving_table or publishing_record:
            assert not record.exists()
            raise OSError('simulated setup failure')
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(output_run.os, 'replace', fail_at_destination)
        with pytest.raises(OSError, match='simulated setup failure'), output_run.search_run(g):
            pytest.fail('Setup error should precede analysis')
    assert record.read_bytes() == previous
    assert all(path.read_text() == path.name for path in tables)
    with output_run.search_run(g):
        pass


def test_search_run_rejects_directory_alias_without_archiving_active_outputs(tmp_path):
    root = tmp_path / 'real'
    root.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    first = {'outdir': str(root), 'output_prefix': 'csubst'}
    second = {'outdir': str(alias), 'output_prefix': 'csubst'}
    with output_run.search_run(first):
        table = root / 'csubst_cb_2.tsv'
        table.write_text('active result\n')
        record = root / 'csubst_search_run.json'
        original = record.read_bytes()
        with pytest.raises(TimeoutError, match='search output lock'):
            with output_run.search_run(second):
                pytest.fail('The second search acquired the active namespace.')
        assert table.read_text() == 'active result\n'
        assert record.read_bytes() == original
        assert not (root / '.csubst_search_history').exists()
    assert json.loads(record.read_text())['status'] == 'complete'


def test_cli_reservation_allows_one_run_but_rejects_nested_search(tmp_path):
    g = {'outdir': str(tmp_path), 'output_prefix': 'csubst'}
    with output_run.search_output_lock(g):
        with output_run.search_run(g):
            with pytest.raises(TimeoutError, match='search output lock'):
                with output_run.search_run(g):
                    pytest.fail('A nested search borrowed the CLI reservation.')
        # Completion of the analysis must not release the CLI's lock while
        # its log and output finalizers are still open.
        with pytest.raises(TimeoutError, match='search output lock'):
            with output_run.search_output_lock(g):
                pytest.fail('The CLI reservation was released before finalization.')
    with output_run.search_run(g):
        pass
    assert json.loads((tmp_path / 'csubst_search_run.json').read_text())['status'] == 'complete'
