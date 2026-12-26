import gzip
import os
import re
import shutil
import stat
import tempfile
import zlib
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import IO, Any, Iterable, Mapping

from csubst import output_safety


@dataclass(frozen=True)
class FastaRecord:
    """A minimal FASTA record with explicit header and identifier semantics."""

    description: str
    sequence: str

    @property
    def id(self) -> str:
        return self.description.split(None, 1)[0]

    @property
    def name(self) -> str:
        return self.id


@contextmanager
def open_gzip_input(
    path: str, *, binary: bool = False, errors: str = 'strict'
) -> Iterator[gzip.GzipFile | TextIOWrapper]:
    """Report gzip failures during streaming reads with the input path."""
    try:
        with (
            gzip.open(path, 'rb') if binary else gzip.open(path, 'rt', encoding='utf-8', errors=errors)
        ) as handle:
            # gzip treats a missing first member like a valid member with no payload.
            info = os.fstat(handle.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_size == 0:
                raise gzip.BadGzipFile('missing gzip header')
            yield handle
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f'Invalid gzip input {path}: {exc}') from exc


def _stream_lines(stream: Iterable[str]) -> Iterator[str]:
    """Recognize CR, LF and CRLF even on streams opened with a specific delimiter."""
    newline = re.compile(r'\r\n?|\n')
    after_cr = False
    for chunk in stream:
        # A stream opened with newline='\r' can split CRLF across reads.
        start = 1 if after_cr and chunk.startswith('\n') else 0
        after_cr = chunk.endswith('\r')
        for match in newline.finditer(chunk, start):
            yield chunk[start:match.start()]
            start = match.end()
        if start < len(chunk):
            yield chunk[start:]


def _open_text_source(source: Any) -> Any:
    if hasattr(source, 'read'):
        return nullcontext(_stream_lines(source))
    path = str(source)
    if path.lower().endswith('.gz'):
        return open_gzip_input(path)
    return open(path, mode='rt', encoding='utf-8')


def _open_text_destination(path: str) -> IO[str]:
    if path.lower().endswith('.gz'):
        return gzip.open(path, mode='wt', encoding='utf-8', newline='\n')
    return open(path, mode='w', encoding='utf-8', newline='\n')


def _source_label(source: Any) -> str:
    if isinstance(source, (str, Path)):
        return str(source)
    return str(getattr(source, 'name', '<stream>'))


def iter_fasta_records(source: Any) -> Generator[FastaRecord, None, None]:
    """Stream FASTA records, treating whitespace as sequence formatting.

    Close the generator when stopping early to release a file opened here.
    Caller-owned text streams remain open.
    """

    description: str | None = None
    sequence_parts: list[str] = []
    source_label = _source_label(source)
    with _open_text_source(source) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip('\r\n')
            is_header = line.startswith('>')
            if is_header and description is not None:
                # First-record readers stop here, before validating the next header.
                yield FastaRecord(description, ''.join(sequence_parts))
            if '\0' in line:
                field = 'header' if is_header else 'sequence'
                raise ValueError(f'Invalid FASTA {field} in {source_label} at line {line_no}: NUL byte.')
            if is_header:
                description = line[1:].strip()
                if description == '':
                    txt = 'Invalid FASTA header in {} at line {}: sequence name is empty.'
                    raise ValueError(txt.format(source_label, line_no))
                sequence_parts = list()
                continue
            if line.strip() == '':
                continue
            if description is None:
                txt = 'Invalid FASTA format in {} at line {}: sequence line appeared before header.'
                raise ValueError(txt.format(source_label, line_no))
            # Match Biopython's FASTA behavior: whitespace is formatting, not
            # part of the biological sequence (including spaces and tabs).
            sequence_parts.append(''.join(line.split()))
    if description is not None:
        yield FastaRecord(description, ''.join(sequence_parts))


def read_fasta_records(source: Any) -> list[FastaRecord]:
    """Read all FASTA records using the shared streaming parser."""
    return list(iter_fasta_records(source))


def records_to_dict(records: Iterable[FastaRecord], key: str = 'description') -> dict[str, str]:
    """Convert records to a dict and reject duplicate selected keys."""

    if key not in {'description', 'id'}:
        raise ValueError("FASTA record key should be 'description' or 'id'.")
    seq_dict: dict[str, str] = {}
    for record in records:
        record_key = record.description if key == 'description' else record.id
        if record_key in seq_dict:
            raise ValueError('Duplicate FASTA header "{}" found.'.format(record_key))
        seq_dict[record_key] = record.sequence
    return seq_dict


def read_fasta_with_aliases(source: Any) -> dict[str, str]:
    """Look up tree tips by full FASTA header or unique first token."""
    sequences: dict[str, str] = {}
    for record in iter_fasta_records(source):
        if record.id in sequences:
            raise ValueError('Duplicate FASTA header "{}" found.'.format(record.id))
        sequences[record.id] = sequences[record.description] = record.sequence
    return sequences


def _write_fasta_stream(
    records: Iterable[FastaRecord], handle: IO[str], line_width: int
) -> int:
    count = 0
    for record in records:
        description = str(record.description).strip()
        if (description == '') or ('\n' in description) or ('\r' in description):
            raise ValueError('FASTA descriptions should be non-empty single lines.')
        if '\0' in description:
            raise ValueError('FASTA header contains a NUL byte.')
        sequence = str(record.sequence)
        if '\0' in sequence:
            raise ValueError('FASTA sequence contains a NUL byte.')
        # Check both embedded line breaks and the starts of the chunks written below.
        if '>' in sequence and (
            '\r>' in sequence or '\n>' in sequence or '>' in sequence[::line_width]
        ):
            raise ValueError("A '>' at the start of a FASTA sequence line would create a new header.")
        handle.write('>{}\n'.format(description))
        if sequence == '':
            handle.write('\n')
        else:
            for start in range(0, len(sequence), line_width):
                handle.write(sequence[start:start + line_width] + '\n')
        count += 1
    return count


def write_fasta_records(
    records: Iterable[FastaRecord], destination: Any, line_width: int = 60
) -> int:
    """Stage FASTA output for paths and write directly to caller-owned streams."""

    line_width = int(line_width)
    if line_width <= 0:
        raise ValueError('FASTA line_width should be > 0.')
    if hasattr(destination, 'write'):
        return _write_fasta_stream(records, destination, line_width)

    path = str(destination)
    if path and not os.path.isabs(path):
        # Iteration can change cwd. Leave symlinks, '..' and trailing separators to open().
        path = os.path.join(os.getcwd(), path)
    output_safety.validate_destination(path)
    # Finish reading even a same-path iterator before opening the file in place.
    with tempfile.TemporaryFile(mode='w+t', encoding='utf-8', newline='\n') as staged:
        count = _write_fasta_stream(records, staged, line_width)
        staged.seek(0)
        # Iteration can change which file the path points to.
        output_safety.validate_destination(path)
        with _open_text_destination(path) as handle:
            shutil.copyfileobj(staged, handle, length=64 * 1024)
    return count


def write_fasta_dict(
    sequences: Mapping[str, str], destination: Any, line_width: int = 60
) -> int:
    def records() -> Iterator[FastaRecord]:
        for name, seq in sequences.items():
            yield FastaRecord(str(name), str(seq))

    return write_fasta_records(records(), destination, line_width=line_width)
