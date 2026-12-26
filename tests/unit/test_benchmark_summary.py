import gzip
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from csubst import main_benchmark


def _summary(path, score="score", ocn="ocn"):
    return main_benchmark._read_cb_summary(path, score, ocn, min_score=5.0, min_ocn=2.0)


@pytest.mark.parametrize("width, expected", [(31, None), (32, {"score", "ocn"})])
def test_summary_projection_threshold(tmp_path, width, expected):
    path = tmp_path / "cb_2.tsv"
    header = ["score", "ocn"] + [f"unused_{i}" for i in range(width - 2)]
    path.write_text("\t".join(header) + "\n" + "7\t" * (width - 1) + "7\n", encoding="utf-8")
    assert main_benchmark._cb_summary_usecols(path, "score", "ocn") == expected


def test_summary_projects_wide_numeric_table(tmp_path):
    path = tmp_path / "cb_2.tsv"
    frame = pd.DataFrame(0, index=range(4), columns=[f"unused_{i}" for i in range(78)])
    frame["OCNany2spe"] = [2, 1, 3, 5]
    frame["omegaCany2spe"] = [5, 30, 9, 4]
    frame.to_csv(path, sep="\t", index=False)

    with patch.object(pd, "read_csv", wraps=pd.read_csv) as read_csv:
        result = _summary(path, "omegaCany2spe", "OCNany2spe")

    assert result == {
        "cb_tsv": str(path),
        "cb_rows": 4,
        "score_column_found": "Y",
        "ocn_column_found": "Y",
        "score_finite": 4,
        "score_max": 30.0,
        "score_median": 7.0,
        "hit_rows": 2,
    }
    read_csv.assert_called_once()
    assert set(read_csv.call_args.kwargs["usecols"]) == {"omegaCany2spe", "OCNany2spe"}


def test_summary_handles_late_mixed_type_in_projected_column(tmp_path):
    path = tmp_path / "cb_2.tsv"
    header = "\t".join(f"unused_{i}" for i in range(78))
    prefix = "7\t" * 78
    path.write_text(
        f"{header}\ts\to\n" + f"{prefix}7\t7\n" * 12_000 + f"{prefix}bad\t7\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _summary(path, "s", "o")
    for warning in caught:
        assert warning.category is pd.errors.DtypeWarning
        assert "mixed types" in str(warning.message)
    assert result["cb_rows"] == 12_001
    assert result["score_finite"] == result["hit_rows"] == 12_000
    assert result["score_max"] == result["score_median"] == 7.0


def test_summary_filters_nonfinite_values_and_coerces_text(tmp_path):
    path = tmp_path / "cb_2.tsv"
    path.write_text(
        "score\tocn\tother\n5\t2\ta\ninf\t3\tb\n-inf\t4\tc\nbad\t3\td\n"
        "\t2\te\n6.5\tbad\tf\n8\tinf\tg\n",
        encoding="utf-8",
    )
    result = _summary(path)
    assert result["cb_rows"] == 7
    assert result["score_finite"] == 3
    assert result["score_max"] == 8.0
    assert result["score_median"] == 6.5
    assert result["hit_rows"] == 1


@pytest.mark.parametrize("content, rows, score_found, ocn_found, finite", [
    (None, 0, "N", "N", 0),
    ("score\tocn\tx\n", 0, "Y", "Y", 0),
    ("score\tocn\tx\ninf\t2\t0\n", 1, "Y", "Y", 0),
    ("score\tother\tx\n8\t3\t0\n", 1, "Y", "N", 1),
    ("other\tocn\tx\n8\t3\t0\n", 1, "N", "Y", 0),
    ("other\n1\n2\n", 2, "N", "N", 0),
])
def test_summary_defaults_and_missing_columns(tmp_path, content, rows, score_found, ocn_found, finite):
    path = tmp_path / "cb_2.tsv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = _summary(path)
    assert result["cb_rows"] == rows
    assert result["score_column_found"] == score_found
    assert result["ocn_column_found"] == ocn_found
    assert result["score_finite"] == finite
    assert result["hit_rows"] == 0
    for key in ("score_max", "score_median"):
        if finite:
            assert result[key] == 8.0
        else:
            assert np.isnan(result[key])


@pytest.mark.parametrize("last_row, error", [
    (b"7\t3\tok\textra\n", pd.errors.ParserError),
    (b"7\t3\t\xff\n", UnicodeDecodeError),
    (b'7\t3\t"unfinished', pd.errors.ParserError),
])
def test_summary_preserves_errors_in_discarded_fields(tmp_path, last_row, error):
    path = tmp_path / "cb_2.tsv"
    header = b"".join(f"unused_{i}\t".encode() for i in range(29))
    prefix = b"0\t" * 29
    path.write_bytes(header + b"score\tocn\tnote\n" + prefix + b"5\t2\tok\n" + prefix + last_row)
    with pytest.raises(error):
        _summary(path)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("width", [3, 32])
@pytest.mark.parametrize("header, row", [
    pytest.param("score\tocn\tnote", "6\x00.0\t2\tok", id="score"),
    pytest.param("score\x00suffix\tocn\tnote", "6\t2\tok", id="header"),
    pytest.param("score\tocn\tnote", "6\t2\tok\x00hidden", id="unused"),
])
def test_summary_rejects_nul_before_scoring(tmp_path, compressed, width, header, row):
    path = tmp_path / ("cb_2.tsv.gz" if compressed else "cb_2.tsv")
    columns = "".join(f"unused_{i}\t" for i in range(width - 3))
    prefix = "0\t" * (width - 3)
    data = f"{columns}{header}\n{prefix}5\t2\tok\n{prefix}{row}\n".encode()
    path.write_bytes(gzip.compress(data) if compressed else data)
    with pytest.raises(ValueError, match="NUL") as error:
        _summary(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("content, score", [
    ('score\tnote\tocn\n"8"\t"two\tfields\nand lines"\t3\n', "score"),
    ("score\tnote\tocn\n8\t#literal\\0\t3\n", "score"),
    ("score\tocn\tnote\nindex\t8\t3\tok\n", "score"),
    ("score\tscore\tocn\n1\t8\t3\n", "score.1"),
])
def test_summary_preserves_pandas_field_and_header_parsing(tmp_path, content, score):
    path = tmp_path / "cb_2.tsv"
    path.write_text(content, encoding="utf-8")
    result = _summary(path, score)
    assert result["cb_rows"] == result["hit_rows"] == 1
    assert result["score_median"] == 8.0


@pytest.mark.parametrize("compressed", [False, True])
def test_summary_with_shared_column(tmp_path, compressed):
    path = tmp_path / ("cb_2.tsv.gz" if compressed else "cb_2.tsv")
    content = b"score\tother\n5\t0\n3\t1\n"
    path.write_bytes(gzip.compress(content) if compressed else content)
    result = _summary(path, ocn="score")
    assert result["cb_rows"] == 2
    assert result["hit_rows"] == 1
    assert result["score_median"] == 4.0
