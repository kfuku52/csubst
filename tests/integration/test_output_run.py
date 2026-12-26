"""Search output ownership through direct and CLI-reserved entry points."""

import json
from pathlib import Path

import pytest

from csubst import output_run


@pytest.fixture
def previous_search(tmp_path):
    g = {'outdir': str(tmp_path), 'output_prefix': 'csubst'}
    tables = [tmp_path / 'csubst_b.tsv', tmp_path / 'csubst_cb_2.tsv']
    with output_run.search_run(g):
        for path in tables:
            path.write_text(path.name)
    record = tmp_path / 'csubst_search_run.json'
    return g, tables, record, record.read_bytes()


@pytest.mark.parametrize('failure', ['second_table', 'new_record'])
def test_failed_rerun_setup_restores_previous_outputs(tmp_path, monkeypatch, previous_search, failure):
    g, tables, record, previous = previous_search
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


@pytest.mark.parametrize('step', ['record', 'first_table', 'last_table', 'running'])
def test_interrupt_after_rename_restores_previous_run(tmp_path, monkeypatch, previous_search, step):
    g, tables, record, previous = previous_search
    replace = output_run.os.replace
    interrupt = KeyboardInterrupt('after rename')
    source = {'record': record, 'first_table': tables[1], 'last_table': tables[0]}.get(step)

    def interrupt_after_replace(src, dst):
        replace(src, dst)
        if Path(src) == source or (step == 'running' and Path(dst) == record and Path(src).parent == tmp_path):
            raise interrupt

    with monkeypatch.context() as patch:
        patch.setattr(output_run.os, 'replace', interrupt_after_replace)
        with pytest.raises(KeyboardInterrupt) as caught, output_run.search_run(g):
            pytest.fail('Setup error should precede analysis')
    assert caught.value is interrupt
    assert all(path.read_text() == path.name for path in tables)
    assert record.read_bytes() == previous
    history = tmp_path / '.csubst_search_history'
    assert not list(history.iterdir())
    with output_run.search_run(g):
        retry = json.loads(record.read_text())
        archive = history / retry['run_id']
        assert retry['status'] == 'running'
        assert [tmp_path / path for path in retry['archived_outputs']] == [
            archive / path.name for path in [*tables, record]
        ]
        assert (archive / record.name).read_bytes() == previous
    assert json.loads(record.read_text())['status'] == 'complete'


def test_interrupt_after_first_publication_removes_running_record(tmp_path, monkeypatch):
    g = {'outdir': str(tmp_path), 'output_prefix': 'csubst'}
    record = tmp_path / 'csubst_search_run.json'
    write = output_run.resource_cache.atomic_write_json

    def interrupt_after_write(path, value):
        write(path, value)
        assert json.loads(record.read_text())['status'] == 'running'
        raise KeyboardInterrupt('after publication')

    with output_run.search_output_lock(g), monkeypatch.context() as patch:
        patch.setattr(output_run.resource_cache, 'atomic_write_json', interrupt_after_write)
        with pytest.raises(KeyboardInterrupt, match='after publication'), output_run.search_run(g):
            pytest.fail('Setup error should precede analysis')
    assert not record.exists()
    assert not (tmp_path / '.csubst_search_history').exists()
    with output_run.search_run(g):
        assert json.loads(record.read_text())['archived_outputs'] == []
    assert json.loads(record.read_text())['status'] == 'complete'


@pytest.mark.parametrize('obstruction', ['file', 'dangling_symlink'])
def test_blocked_table_restore_keeps_completion_in_history(tmp_path, monkeypatch, previous_search, obstruction):
    g, tables, record, previous = previous_search
    write = output_run.resource_cache.atomic_write_json
    blocked = tables[0]

    def obstruct_after_write(path, value):
        write(path, value)
        if obstruction == 'file':
            blocked.write_text('new occupant')
        else:
            blocked.symlink_to('missing')
        raise KeyboardInterrupt('after publication')

    monkeypatch.setattr(output_run.resource_cache, 'atomic_write_json', obstruct_after_write)
    with pytest.raises(KeyboardInterrupt, match='after publication'), output_run.search_run(g):
        pytest.fail('Setup error should precede analysis')
    if obstruction == 'file':
        assert blocked.read_text() == 'new occupant'
    else:
        assert blocked.readlink() == Path('missing')
    assert not record.exists()
    archive, = (tmp_path / '.csubst_search_history').iterdir()
    assert (archive / record.name).read_bytes() == previous
    assert (archive / blocked.name).read_text() == blocked.name
    assert tables[1].read_text() == tables[1].name


@pytest.mark.parametrize('occupant', ['another_run', 'complete', 'invalid', 'symlink'])
def test_rollback_preserves_unowned_record(tmp_path, monkeypatch, previous_search, occupant):
    g, tables, record, previous = previous_search
    write = output_run.resource_cache.atomic_write_json
    other = tmp_path / 'other.json'

    def replace_running_record(path, value):
        write(path, value)
        if occupant == 'symlink':
            record.rename(other)
            record.symlink_to(other)
        else:
            if occupant == 'invalid':
                other.write_text('unrecognized record')
            else:
                change = {'run_id': 'another'} if occupant == 'another_run' else {'status': 'complete'}
                write(other, {**value, **change})
            record.write_bytes(other.read_bytes())
        raise OSError('publication failed')

    monkeypatch.setattr(output_run.resource_cache, 'atomic_write_json', replace_running_record)
    with pytest.raises(OSError, match='publication failed'), output_run.search_run(g):
        pytest.fail('Setup error should precede analysis')
    assert record.is_symlink() == (occupant == 'symlink')
    assert record.read_bytes() == other.read_bytes()
    archive, = (tmp_path / '.csubst_search_history').iterdir()
    assert (archive / record.name).read_bytes() == previous
    assert all(path.read_text() == path.name for path in tables)


def test_blocked_marker_removal_still_recovers_tables(tmp_path, monkeypatch, previous_search):
    g, tables, record, previous = previous_search
    write = output_run.resource_cache.atomic_write_json
    unlink = Path.unlink
    blocked = PermissionError('cannot remove marker')

    def interrupt_after_write(path, value):
        write(path, value)
        raise KeyboardInterrupt('after publication')

    def deny_marker_removal(path, **kwargs):
        if path == record:
            raise blocked
        unlink(path, **kwargs)

    monkeypatch.setattr(output_run.resource_cache, 'atomic_write_json', interrupt_after_write)
    monkeypatch.setattr(Path, 'unlink', deny_marker_removal)
    with pytest.raises(KeyboardInterrupt, match='after publication') as caught, output_run.search_run(g):
        pytest.fail('Setup error should precede analysis')
    assert caught.value.__cause__ is blocked
    assert json.loads(record.read_text())['status'] == 'running'
    assert all(path.read_text() == path.name for path in tables)
    archive, = (tmp_path / '.csubst_search_history').iterdir()
    assert (archive / record.name).read_bytes() == previous


def test_interrupt_during_table_recovery_preserves_setup_error(tmp_path, monkeypatch, previous_search):
    g, tables, record, previous = previous_search
    setup_error = OSError('publication failed')
    interrupt = KeyboardInterrupt('during rollback')
    link = output_run.os.link

    def fail_setup(path, value):
        raise setup_error

    def interrupt_restore(src, dst, **kwargs):
        assert not record.exists()
        link(src, dst, **kwargs)
        raise interrupt

    monkeypatch.setattr(output_run.resource_cache, 'atomic_write_json', fail_setup)
    monkeypatch.setattr(output_run.os, 'link', interrupt_restore)
    with pytest.raises(OSError) as caught, output_run.search_run(g):
        pytest.fail('Setup error should precede analysis')
    assert caught.value is setup_error
    assert caught.value.__cause__ is interrupt
    assert not record.exists()
    archive, = (tmp_path / '.csubst_search_history').iterdir()
    assert (archive / record.name).read_bytes() == previous
    assert all((archive / path.name).read_text() == path.name for path in tables)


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
