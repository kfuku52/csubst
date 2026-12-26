import gzip
import io
from collections import OrderedDict

import numpy as np
import pytest

from csubst import output_safety, parser_iqtree, sequence_io
from csubst._vendor import pyvolve
from csubst._vendor.pyvolve.evolver import Evolver


def test_read_fasta_records_preserves_descriptions_and_uses_first_token_as_id():
    source = io.StringIO(">seq1 description here\r\nAA\r\nAA\r\n>seq2\r\nTTTT\r\n")
    records = sequence_io.read_fasta_records(source)
    assert [(record.description, record.id, record.sequence) for record in records] == [
        ("seq1 description here", "seq1", "AAAA"),
        ("seq2", "seq2", "TTTT"),
    ]


@pytest.mark.parametrize('compressed', [False, True])
def test_alignment_site_count_uses_fasta_whitespace_rules(tmp_path, compressed):
    path = tmp_path / ('alignment.fa.gz' if compressed else 'alignment.fa')
    opener = gzip.open if compressed else open
    with opener(path, 'wt', encoding='utf-8', newline='') as handle:
        handle.write('>A\n AT G\t\r\nGC T\r\n>B\nATGCCC\n')
    assert sequence_io.read_fasta_records(path)[0].sequence == 'ATGGCT'
    assert parser_iqtree._infer_num_input_site_from_alignment_file(path) == 2


def test_fasta_iterator_stops_before_reading_second_sequence():
    class FirstRecordOnly(io.StringIO):
        def __next__(self):
            line = super().__next__()
            if line.startswith('SHOULD_NOT_READ'):
                raise AssertionError('Read beyond the requested record')
            return line

    source = FirstRecordOnly('>A\nATG GCT\n>B\nSHOULD_NOT_READ\n')
    records = sequence_io.iter_fasta_records(source)
    assert next(records).sequence == 'ATGGCT'
    records.close()
    assert not source.closed


@pytest.mark.parametrize("filename", ["alignment.fa", "alignment.fa.gz"])
@pytest.mark.parametrize("tail, line", [(">B bad\0name", 4), (">B\r\nA\0G", 5)])
def test_fasta_reader_reports_nul_only_when_record_is_consumed(tmp_path, filename, tail, line):
    path = tmp_path / filename
    data = (">A\r\nATG\r\n\r\n" + tail).encode()
    path.write_bytes(gzip.compress(data) if filename.endswith(".gz") else data)

    assert parser_iqtree._infer_num_input_site_from_alignment_file(path) == 1
    with pytest.raises(ValueError, match="NUL") as exc:
        sequence_io.read_fasta_records(path)
    assert f"{path} at line {line}" in str(exc.value)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_fasta_stream_reports_nul_on_physical_line(newline):
    data = io.BytesIO(b">A\r\nATG\n\r>B\0bad")
    with io.TextIOWrapper(data, encoding="utf-8", newline=newline) as source:
        records = sequence_io.iter_fasta_records(source)
        assert next(records) == sequence_io.FastaRecord("A", "ATG")
        with pytest.raises(ValueError, match="<stream> at line 4.*NUL"):
            next(records)
        assert not source.closed


def test_read_fasta_records_rejects_sequence_before_header():
    with pytest.raises(ValueError, match="sequence line appeared before header"):
        sequence_io.read_fasta_records(io.StringIO("AAAA\n>seq1\nTTTT\n"))


def test_records_to_dict_rejects_duplicate_selected_ids():
    records = sequence_io.read_fasta_records(
        io.StringIO(">seq1 first\nAAAA\n>seq1 second\nTTTT\n")
    )
    with pytest.raises(ValueError, match="Duplicate FASTA header"):
        sequence_io.records_to_dict(records, key="id")


def test_write_fasta_records_uses_legacy_60_column_wrapping():
    output = io.StringIO()
    count = sequence_io.write_fasta_records(
        [sequence_io.FastaRecord("seq1", "A" * 65), sequence_io.FastaRecord("empty", "")],
        output,
    )
    assert count == 2
    assert output.getvalue() == ">seq1\n{}\nAAAAA\n>empty\n\n".format("A" * 60)


@pytest.mark.parametrize("name, sequence, error", [
    ("bad\0name", "AC", "NUL"),
    ("ok", "ACGT\0", "NUL"),
    ("ok", ">two", ">"),
    ("ok", "X\r>two", ">"),
    ("ok", "X\n>two", ">"),
    ("ok", "XXX>two", ">"),
])
def test_fasta_writer_validates_before_emitting_record(name, sequence, error):
    output = io.StringIO()
    with pytest.raises(ValueError, match=error):
        sequence_io.write_fasta_dict({"first": "AC", name: sequence}, output, line_width=3)
    assert not output.closed
    assert output.getvalue() == ">first\nAC\n"


def test_fasta_writer_allows_internal_greater_than_and_whitespace():
    output = io.StringIO()
    record = sequence_io.FastaRecord("seq a > b", "A>? \t>X")
    assert sequence_io.write_fasta_records([record], output, line_width=3) == 1
    assert output.getvalue() == ">seq a > b\nA>?\n \t>\nX\n"
    output.seek(0)
    assert sequence_io.read_fasta_records(output) == [sequence_io.FastaRecord("seq a > b", "A>?>X")]


def test_fasta_io_supports_gzip_paths(tmp_path):
    path = tmp_path / "records.fa.gz"
    sequence_io.write_fasta_dict(OrderedDict([("a", "AAAA"), ("b", "TTTT")]), path)
    with gzip.open(path, mode="rt", encoding="utf-8") as handle:
        assert handle.read() == ">a\nAAAA\n>b\nTTTT\n"
    assert [record.id for record in sequence_io.read_fasta_records(path)] == ["a", "b"]


@pytest.mark.parametrize("damage", ["header", "deflate", "truncated", "crc"])
def test_fasta_reader_reports_corrupt_gzip_path(tmp_path, damage):
    path = tmp_path / "records.fa.GZ"
    data = bytearray(gzip.compress(b">A\nATG\n>B\nGCT\n"))
    if damage == "header":
        data[0] ^= 1
    elif damage == "deflate":
        data[10] |= 0x06  # Reserved DEFLATE block type after the fixed gzip header.
    elif damage == "truncated":
        del data[-1:]
    else:
        data[-8] ^= 1
    path.write_bytes(data)

    with pytest.raises(ValueError, match="(?i)gzip") as exc:
        sequence_io.read_fasta_records(path)
    assert str(path) in str(exc.value)


def test_fasta_reader_distinguishes_empty_gzip_member_from_missing_header(tmp_path):
    path = tmp_path / "empty.fa.gz"
    path.write_bytes(gzip.compress(b""))
    assert sequence_io.read_fasta_records(path) == []
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty.fa.gz"):
        sequence_io.read_fasta_records(path)


def test_gzip_iterator_reports_late_corruption_only_when_consumed(tmp_path):
    path = tmp_path / "records.fa.gz"
    path.write_bytes(gzip.compress(b">A\nATG\n>B\n" + b"GCT\n" * 8192)[:-1])
    records = sequence_io.iter_fasta_records(path)
    assert next(records).sequence == "ATG"
    with pytest.raises(ValueError, match="records.fa.gz"):
        next(records)


def test_write_fasta_records_keeps_relative_destination_when_iterator_changes_cwd(tmp_path, monkeypatch):
    start = tmp_path / "A"
    other = tmp_path / "B"
    start.mkdir()
    other.mkdir()
    (other / "out.fa").write_bytes(b"keep me\n")
    monkeypatch.chdir(start)

    def records():
        yield sequence_io.FastaRecord("seq", "AC")
        monkeypatch.chdir(other)

    assert sequence_io.write_fasta_records(records(), "out.fa") == 1
    assert (other / "out.fa").read_bytes() == b"keep me\n"
    assert (start / "out.fa").read_bytes() == b">seq\nAC\n"


def test_fasta_relative_destination_follows_symlink_before_parent(tmp_path, monkeypatch):
    child = tmp_path / "target" / "child"
    child.mkdir(parents=True)
    (tmp_path / "link").symlink_to(child, target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    sequence_io.write_fasta_dict({"seq": "AC"}, "link/../out.fa")

    assert (child.parent / "out.fa").read_bytes() == b">seq\nAC\n"
    assert not (tmp_path / "out.fa").exists()


def test_fasta_relative_destination_preserves_trailing_separator(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "out.fa"
    path.write_bytes(b"keep me\n")
    with pytest.raises(OSError):
        sequence_io.write_fasta_dict({"seq": "AC"}, "out.fa/")
    assert path.read_bytes() == b"keep me\n"


@pytest.mark.parametrize("filename", ["records.fa", "records.fa.gz"])
def test_write_fasta_records_can_rewrap_its_own_input(tmp_path, filename):
    path = tmp_path / filename
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as handle:
        handle.write(">α first\nACGT\n>empty\n\n")

    count = sequence_io.write_fasta_records(sequence_io.iter_fasta_records(path), path, line_width=3)

    assert count == 2
    with opener(path, "rb") as handle:
        assert handle.read() == ">α first\nACG\nT\n>empty\n\n".encode()


@pytest.mark.parametrize("filename", ["records.fa", "records.fa.gz"])
@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("error", [ValueError, UnicodeEncodeError, RuntimeError, KeyboardInterrupt])
def test_fasta_generation_failure_leaves_destination_untouched(tmp_path, filename, existing, error):
    path = tmp_path / filename
    original = b">original\nACTG\n"
    if filename.endswith(".gz"):
        original = gzip.compress(original)
    if existing:
        path.write_bytes(original)

    def failing_records():
        yield sequence_io.FastaRecord("first", "AC")
        raise error("iteration stopped")

    with pytest.raises(error):
        if error is ValueError:
            sequence_io.write_fasta_dict({"first": "AC", "bad\nheader": "T"}, path)
        elif error is UnicodeEncodeError:
            sequence_io.write_fasta_dict({"first": "AC", "second": "\ud800"}, path)
        else:
            sequence_io.write_fasta_records(failing_records(), path)

    if existing:
        assert path.read_bytes() == original
    else:
        assert not path.exists()


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_fasta_rejects_protected_input_before_iteration(tmp_path, alias):
    source = tmp_path / "input.fa"
    source.write_bytes(b">input\nAC\n")
    path = source if alias == "direct" else tmp_path / "alias.fa"
    if alias == "symlink":
        path.symlink_to(source)
    elif alias == "hardlink":
        path.hardlink_to(source)

    class UnreadableMapping(dict):
        def items(self):
            pytest.fail("Accessed records before checking the destination")

    records = iter([sequence_io.FastaRecord("first", "AC")])
    with output_safety.output_context([("input alignment", source)]):
        with pytest.raises(ValueError, match="must not overwrite input alignment"):
            sequence_io.write_fasta_records(records, str(path))
        assert next(records).description == "first"
        with pytest.raises(ValueError, match="must not overwrite input alignment"):
            sequence_io.write_fasta_dict(UnreadableMapping(), path)
    assert source.read_bytes() == b">input\nAC\n"


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_write_fasta_records_rechecks_log_alias_created_by_iterator(tmp_path, alias):
    log = tmp_path / "run.log"
    log.write_bytes(b"existing log\n")
    path = tmp_path / "records.fa.gz"

    def records():
        yield sequence_io.FastaRecord("first", "AC")
        if alias == "symlink":
            path.symlink_to(log)
        else:
            path.hardlink_to(log)

    with output_safety.output_context([("CLI log", log)]):
        with pytest.raises(ValueError, match="must not overwrite CLI log"):
            sequence_io.write_fasta_records(records(), path)
    assert path.samefile(log)
    assert log.read_bytes() == b"existing log\n"


def test_write_fasta_dict_preserves_unprotected_links_and_mode(tmp_path):
    target = tmp_path / "target.fa"
    target.write_bytes(b"old")
    target.chmod(0o640)
    link = tmp_path / "link.fa"
    link.symlink_to(target)
    alias = tmp_path / "alias.fa"
    alias.hardlink_to(target)

    assert sequence_io.write_fasta_dict({"seq": "ACT"}, link, line_width=2) == 1
    assert link.is_symlink()
    assert link.samefile(alias)
    assert alias.stat().st_mode & 0o777 == 0o640
    assert alias.read_bytes() == b">seq\nAC\nT\n"


def test_write_fasta_dict_does_not_create_missing_parents(tmp_path):
    parent = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        sequence_io.write_fasta_dict({"seq": "AC"}, parent / "out.fa.gz")
    assert not parent.exists()


def test_write_fasta_records_streams_immediately_and_leaves_failed_stream_open():
    output = io.StringIO()

    def records():
        yield sequence_io.FastaRecord("first", "AC")
        assert output.getvalue() == ">first\nAC\n"
        raise RuntimeError("iteration stopped")

    with pytest.raises(RuntimeError, match="iteration stopped"):
        sequence_io.write_fasta_records(records(), output)
    assert not output.closed
    assert output.getvalue() == ">first\nAC\n"


def test_vendored_pyvolve_read_frequencies_uses_fasta_and_alignment_columns(tmp_path):
    path = tmp_path / "alignment.fa"
    path.write_text(">a\nAC\n>b\nAT\n", encoding="utf-8")
    reader = pyvolve.ReadFrequencies("nucleotide", file=str(path), columns=[2])
    observed = reader.compute_frequencies()
    assert np.allclose(observed, np.array([0.0, 0.5, 0.0, 0.5]))


def test_vendored_pyvolve_read_frequencies_rejects_non_alignment_columns(tmp_path):
    path = tmp_path / "sequences.fa"
    path.write_text(">a\nAC\n>b\nATT\n", encoding="utf-8")
    with pytest.raises(TypeError, match="does not appear to be an.*alignment"):
        pyvolve.ReadFrequencies("nucleotide", file=str(path), columns=[1])


def test_vendored_pyvolve_rejects_non_fasta_input_format(tmp_path):
    path = tmp_path / "alignment.phy"
    path.write_text("2 2\na AC\nb AT\n", encoding="utf-8")
    with pytest.raises(TypeError, match="Only FASTA input"):
        pyvolve.ReadFrequencies("nucleotide", file=str(path), format="phylip")


def test_vendored_pyvolve_evolver_writes_fasta_and_rejects_other_formats(tmp_path):
    evolver = Evolver.__new__(Evolver)
    evolver.seqfile = str(tmp_path / "simulated.fa")
    evolver.seqfmt = "fasta"
    evolver._write_sequences(OrderedDict([("tip1", "A" * 65), ("tip2", "TT")]))
    assert (tmp_path / "simulated.fa").read_text(encoding="utf-8") == (
        ">tip1\n{}\nAAAAA\n>tip2\nTT\n".format("A" * 60)
    )

    evolver.seqfmt = "phylip"
    with pytest.raises(TypeError, match="Only FASTA output"):
        evolver._write_sequences(OrderedDict([("tip1", "AAAA")]))
