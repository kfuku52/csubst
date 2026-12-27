"""TSV input and output for pandas."""

from collections.abc import Iterable, Iterator
import re


_UNQUOTED = re.compile(r'[^\t#\r\n]*')
_QUOTED = re.compile(r'[^"]*(?:""[^"]*)*')


class NulByteError(ValueError):
    """A TSV contains a byte that would silently truncate a pandas field."""

    def __init__(self, path):
        super().__init__(f'{path}: NUL byte in TSV input.')


class _NulCheckedReader:
    """Check decompressed chunks as pandas requests them, before column selection."""

    def __init__(self, handle, path):
        self.handle = handle
        self.path = path

    def read(self, size: int) -> bytes:
        chunk = self.handle.read(size)
        if b'\x00' in chunk:
            raise NulByteError(self.path)
        return chunk


def read_with_literal_column(source, column, **kwargs):
    """Keep an identifier column literal without changing NA rules for other fields."""
    import pandas as pd

    # pandas 3.1 can recognize NA markers even after a string converter.
    # Keep labels as bytes through inference, then restore the original text.
    frame = pd.read_csv(source, converters={column: str.encode}, **kwargs)
    if column in frame and not frame.empty:
        frame[column] = frame[column].str.decode("utf-8")
    return frame


def read_without_nul(path, *, literal_column=None, **kwargs):
    """Reject NUL bytes and leave TSV parsing and compression inference to pandas."""
    import pandas as pd

    with pd.io.common.get_handle(path, 'rb', compression='infer', is_text=False) as source:
        reader = _NulCheckedReader(source.handle, path)
        if literal_column is not None:
            return read_with_literal_column(reader, literal_column, sep='\t', **kwargs)
        return pd.read_csv(reader, sep='\t', **kwargs)


def _records(handle: Iterable[str]) -> Iterator[tuple[int, list[str]]]:
    """Keep raw TSV fields, including quoted tabs, newlines and # characters."""
    row = []
    quoted: list[str] = []
    for number, line in enumerate(handle, 1):
        if '\x00' in line:
            raise ValueError(f'NUL byte on line {number}.')
        if not quoted and '"' not in line:
            text = line.partition('#')[0].rstrip('\r\n')
            if text.strip(' '):
                yield number, text.split('\t')
            continue
        if not quoted and line.lstrip(' ').startswith('#'):
            continue
        pos = 0
        while True:
            start = pos
            if quoted or line.startswith('"', pos):
                part = _QUOTED.match(line, pos if quoted else pos + 1)
                assert part is not None  # Both field patterns can match the empty string.
                if part.end() == len(line):  # The quoted field continues on the next line.
                    quoted.append(line[pos:])
                    break
                pos = part.end() + 1
                while pos < len(line) and line[pos] == ' ':
                    pos += 1
                if pos < len(line) and line[pos] not in '\t#\r\n':
                    raise ValueError(f'Unexpected text after closing quote on line {number}.')
                quoted.append(line[start:pos])
                row.append(''.join(quoted))
                quoted.clear()
            else:
                part = _UNQUOTED.match(line, pos)
                assert part is not None
                pos = part.end()
                row.append(line[start:pos])
            if pos == len(line) or line[pos] != '\t':
                yield number, row
                row = []
                break
            pos += 1
    if quoted:
        raise ValueError(f'Unterminated quoted field at line {number}.')


class CheckedReader:
    """Stream quoted TSV records to pandas, checking widths before any column selection."""

    def __init__(self, handle):
        self.records = _records(handle)
        _, header = next(self.records, (0, []))
        self.width = len(header)
        names, self.positions = self._select_columns(header)
        self.pending = '\t'.join(names) + '\n'

    def _select_columns(self, header: list[str]) -> tuple[Iterable[str], list[int] | None]:
        return header, None

    def read(self, size=-1):
        lines = [self.pending]
        length = len(self.pending)
        while size < 0 or length < size:
            record = next(self.records, None)
            if record is None:
                break
            number, row = record
            if len(row) != self.width:
                raise ValueError(f'Line {number}: expected {self.width} fields, found {len(row)}.')
            if self.positions is not None:
                row = [row[i] for i in self.positions]
            line = '\t'.join(row) + '\n'
            lines.append(line)
            length += len(line)
        text = ''.join(lines)
        self.pending = text[size:] if size >= 0 else ''
        return text[:size] if size >= 0 else text


def write_dataframe(
    dataframe,
    output_path,
    *,
    float_format=None,
    chunksize=10000,
    header=True,
    mode='w',
    report_context=None,
):
    """Write a DataFrame as a pandas-compatible, bounded-memory UTF-8 TSV."""
    if report_context is not None:
        from csubst import event_reporting
        dataframe = event_reporting.annotate(dataframe, report_context)
    from csubst import output_safety
    output_safety.validate_destination(output_path)
    if chunksize is None:
        chunksize = max(1, int(dataframe.shape[0]))
    chunksize = max(1, int(chunksize))
    if dataframe.shape[1] == 0:
        # Preserve the historical csv.writer behavior: an empty header is one
        # newline and zero-column data rows emit nothing. Keep the shared
        # pandas writer so compression and caller-owned streams still work.
        dataframe = dataframe.iloc[:0]
    dataframe.to_csv(
        output_path,
        sep='\t',
        index=False,
        float_format=float_format,
        lineterminator='\n',
        chunksize=chunksize,
        header=header,
        mode=mode,
        encoding='utf-8',
        na_rep='NA' if report_context is not None else '',
    )
    return None
