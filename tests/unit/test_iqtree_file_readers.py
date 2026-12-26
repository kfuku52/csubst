import bz2
import gzip

import numpy as np
import pytest

from csubst import parser_iqtree, sequence_io


def _get_base_g(tmp_path, iqtree_text, log_text):
    iqtree_file = tmp_path / "sample.iqtree"
    log_file = tmp_path / "sample.log"
    alignment_file = tmp_path / "sample.fa"
    iqtree_file.write_text(iqtree_text)
    log_file.write_text(log_text)
    alignment_file.write_text(
        ">seq1\n"
        "AAAAACAAGAAGAAG\n"
        ">seq2\n"
        "AAAAACAACAAGAAG\n"
    )
    g = {
        "path_iqtree_iqtree": str(iqtree_file),
        "path_iqtree_log": str(log_file),
        "alignment_file": str(alignment_file),
        "codon_orders": np.array(["AAA", "AAC", "AAG"]),
        "float_type": np.float64,
    }
    return g


def test_read_iqtree_detects_v2_and_parses_equilibrium_frequency(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 2.3.6 for MacOS Intel 64-bit built Aug  4 2024
Model of substitution: ECMK07+F+R4
  pi(AAA) = 0.2  pi(AAC) = 0.3
  pi(AAG) = 0.5
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    g = parser_iqtree.read_iqtree(g, eq=True)
    assert g["substitution_model"] == "ECMK07+F+R4"
    assert g["iqtree_output_version_major"] == 2
    assert g["iqtree_parser"] == "iqtree2"
    np.testing.assert_allclose(g["equilibrium_frequency"], [0.2, 0.3, 0.5], atol=1e-12)


def test_read_iqtree_detects_v3_and_parses_scientific_notation(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025
Model of substitution: ECMK07+F+R4
 pi(AAA)=2.0e-01 pi(AAC)=3.0e-01
 pi(AAG)=5.0e-01
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    g = parser_iqtree.read_iqtree(g, eq=True)
    assert g["substitution_model"] == "ECMK07+F+R4"
    assert g["iqtree_output_version_major"] == 3
    assert g["iqtree_parser"] == "iqtree3"
    np.testing.assert_allclose(g["equilibrium_frequency"], [0.2, 0.3, 0.5], atol=1e-12)


def test_read_iqtree_v3_mixed_exponents_do_not_get_overridden_by_legacy_pattern(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025
Model of substitution: ECMK07+F+R4
 pi(AAA)=2.0e-01 pi(AAC)=3.0e-02
 pi(AAG)=5.0e-03
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    g = parser_iqtree.read_iqtree(g, eq=True)
    expected = np.array([2.0e-01, 3.0e-02, 5.0e-03], dtype=float)
    expected /= expected.sum()
    np.testing.assert_allclose(g["equilibrium_frequency"], expected, atol=1e-12)


def test_read_iqtree_v3_mixed_spacing_scientific_notation_parses_all_codons_correctly(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025
Model of substitution: ECMK07+F+R4
 pi( AAA ) = 2.000000e-01   pi(AAC)=3.000000E-01
 pi(AAG)=5.000000e-01
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    g = parser_iqtree.read_iqtree(g, eq=True)
    np.testing.assert_allclose(g["equilibrium_frequency"], [0.2, 0.3, 0.5], atol=1e-12)


def test_read_iqtree_iqtree2_missing_frequency_raises_clear_error(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 2.3.6 for Linux 64-bit built Jan  1 2025
Model of substitution: ECMK07+F+R4
 pi(AAA)=0.2 pi(AAC)=0.3
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    with pytest.raises(AssertionError, match="Missing codon"):
        parser_iqtree.read_iqtree(g, eq=True)


@pytest.mark.parametrize('model, expected', [
    ('ECMK07_GY0K+F+R4', [2/3, 1/3, 0]),
    ('ECMK07+F+R4', [2.5/4, 1/4, .5/4]),
])
def test_missing_report_frequencies_with_an_ambiguous_codon(tmp_path, model, expected):
    report = f'IQ-TREE multicore version 3.1.4\nModel of substitution: {model}\n'
    g = _get_base_g(tmp_path, report, '')
    (tmp_path / 'sample.fa').write_text('>seq1\nAAAAACAAR\n>seq2\nAAA---TGA\n')
    np.testing.assert_allclose(parser_iqtree.read_iqtree(g)['equilibrium_frequency'], expected)


@pytest.mark.parametrize('version', ['2.3.6', '3.0.1'])
def test_equal_frequency_model_does_not_require_pi_entries_or_use_empirical_counts(tmp_path, version):
    text = 'IQ-TREE multicore version {}\nModel of substitution: GY+FQ\n'.format(version)
    g = _get_base_g(tmp_path, text, '')
    result = parser_iqtree.read_iqtree(g)
    assert result['equilibrium_frequency'] == pytest.approx([1/3, 1/3, 1/3])


def test_read_iqtree_iqtree3_missing_frequency_falls_back_to_alignment_empirical(tmp_path):
    iqtree_text = """
IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025
Model of substitution: ECMK07+F+R4
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text="")
    g = parser_iqtree.read_iqtree(g, eq=True)
    assert g["iqtree_parser"] == "iqtree3"
    np.testing.assert_allclose(g["equilibrium_frequency"], [0.2, 0.3, 0.5], atol=1e-12)


def test_read_log_parses_omega_kappa_and_codon_table_from_v3_style_log(tmp_path):
    iqtree_text = "IQ-TREE multicore version 3.0.1 for Linux 64-bit built Jan  1 2025\n"
    log_text = """
Converting to codon sequences with genetic code 1 ...
Nonsynonymous/synonymous ratio (omega): 1.23e-01
Transition/transversion ratio (kappa): 2.34E+00
"""
    g = _get_base_g(tmp_path=tmp_path, iqtree_text=iqtree_text, log_text=log_text)
    g = parser_iqtree.read_log(g)
    assert g["iqtree_output_version_major"] == 3
    assert g["reconstruction_codon_table"] == 1
    assert g["omega"] == pytest.approx(0.123)
    assert g["kappa"] == pytest.approx(2.34)


@pytest.mark.parametrize("data", [b"", b"not gzip"])
def test_state_gzip_header_error_names_path(tmp_path, data):
    path = tmp_path / "toy.state.GZ"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Invalid gzip input") as exc:
        parser_iqtree._read_state_header_columns(path)
    assert str(path) in str(exc.value)


def test_state_gzip_reports_bad_crc_only_when_rows_reach_it(tmp_path):
    path = tmp_path / "toy.state.gz"
    data = bytearray(gzip.compress(b"Node\tSite\tState\tp_AAA\nN\t1\tAAA\t1\n" + b"# padding\n" * 2048))
    data[-8] ^= 1
    path.write_bytes(data)

    assert parser_iqtree._read_state_header_columns(path) == ["Node", "Site", "State", "p_AAA"]
    rows = parser_iqtree._iter_state_rows(path)
    assert next(rows) == ("N", "1", "AAA", "1", 2)
    with pytest.raises(ValueError, match="Invalid gzip input") as exc:
        next(rows)
    assert str(path) in str(exc.value)


def test_state_utf8_replacement_does_not_affect_fasta_or_binary_reads(tmp_path):
    path = tmp_path / "toy.state.gz"
    path.write_bytes(gzip.compress(b"Node\tSite\tState\tp_AAA\nN\xff\t1\tAAA\t1\n"))
    assert list(parser_iqtree._iter_state_rows(path)) == [("N\ufffd", "1", "AAA", "1", 2)]

    fasta = tmp_path / "toy.fa.gz"
    data = b">N\xff\nAAA\n"
    fasta.write_bytes(gzip.compress(data))
    with pytest.raises(UnicodeDecodeError):
        sequence_io.read_fasta_records(fasta)
    with sequence_io.open_gzip_input(str(fasta), binary=True) as handle:
        assert handle.read() == data


def test_read_state_rejects_nucleotide_input(tmp_path):
    state_file = tmp_path / "toy_nuc.state.tsv"
    state_file.write_text(
        "Node\tSite\tState\tp_A\tp_C\tp_G\tp_T\n",
        encoding="utf-8",
    )
    with pytest.raises(NotImplementedError, match="Nucleotide ancestral-state input is obsolete"):
        parser_iqtree.read_state({"iqtree_state": str(state_file)})


def test_read_state_rejects_protein_input(tmp_path):
    state_file = tmp_path / "toy_pep.state.tsv"
    header = "Node\tSite\tState\t" + "\t".join(["p_AA{}".format(i) for i in range(20)]) + "\n"
    state_file.write_text(header, encoding="utf-8")
    with pytest.raises(NotImplementedError, match="Protein ancestral-state input is obsolete"):
        parser_iqtree.read_state({"iqtree_state": str(state_file)})


def test_read_state_rejects_duplicate_codon_columns(tmp_path):
    state_file = tmp_path / "toy_dup.state.tsv"
    codon_cols = ["p_C{:02d}".format(i) for i in range(20)] + ["p_AAA", "p_p_AAA"]
    header = "Node\tSite\tState\t" + "\t".join(codon_cols) + "\n"
    state_file.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate codon state columns"):
        parser_iqtree.read_state({"iqtree_state": str(state_file)})


def test_read_rate_falls_back_to_rate_column_when_c_rate_is_missing(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\tRate\n"
        "1\t0.5\n"
        "2\t1.5\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 2}
    out = parser_iqtree.read_rate(g)
    np.testing.assert_allclose(out, [0.5, 1.5], atol=1e-12)


def test_read_rate_prefers_posterior_mean_rate_and_retains_categorized_rate(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\tRate\tC_Rate\n"
        "1\t0.25\t0.10\n"
        "2\t1.75\t2.00\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 2}

    out = parser_iqtree.read_rate(g)

    np.testing.assert_allclose(out, [0.25, 1.75], atol=1e-12)
    np.testing.assert_allclose(g["iqtree_categorized_rate_values"], [0.10, 2.00], atol=1e-12)
    assert g['iqtree_rate_column'] == 'Rate'


@pytest.mark.parametrize('suffix,compress', [('.gz', gzip.compress), ('.bz2', bz2.compress)])
def test_read_rate_preserves_quoted_fields_comments_and_column_spelling(tmp_path, suffix, compress):
    rate_file = tmp_path / ('fit.rate' + suffix)
    data = (
        '\ufeff# IQ-TREE\t"notes\n\n'
        '" C_rATe "\t"note\t#1"\t sITe \t" rATE "\tRate.1\n'
        '"1.25"\t"two ""words""\n#still a field"\t2e0\t"1.5"\t9\n'
        '# ignored\n   \n'
        '0.25\t\t1.0000000000005\t5e-1\t8 # ignored\ttoo\n'
    )
    rate_file.write_bytes(compress(data.encode('utf-8')))
    g = dict(path_iqtree_rate=rate_file, num_input_site=2)
    np.testing.assert_array_equal(parser_iqtree.read_rate(g), [0.5, 1.5])
    np.testing.assert_array_equal(g['iqtree_categorized_rate_values'], [0.25, 1.25])
    assert g['iqtree_rate_column'] == 'rATE'


@pytest.mark.parametrize('data,cause', [
    ('Site\tRate\tCat\tC_Rate\n1\t1\t3\t0.5\t9\n2\t2\t4\t1.3\t8\n', 'expected 4 fields'),
    ('Site\tRate\n1\t1\n2\t2\t3\n', 'expected 2 fields'),
    ('Site\tRate\tCat\n1\t1\t3\n2\t2\n', 'expected 3 fields'),
    ('Site\tRate\n1\t1\n2\t"1.5"9\n', 'quote'),
    ('Site\tRate\n1\t1\n2\t"1.5\n', 'quote'),
    ('Site\tRate\x00junk\n1\t1\n2\t2\n', 'NUL'),
    ('Site\tRate\n1\t1\n2\x00.5\t2\n', 'NUL'),
    ('Site\tRate\n1\t1\x009\n2\t2\n', 'NUL'),
    ('Site\tRate\tC_Rate\n1\t1\t"0.5\x009"\n2\t2\t1.5\n', 'NUL'),
    ('# no header\n\n', 'header'),
    ('1\t0.5\n', 'Site'),
    ('Site\tCat\n', 'Rate'),
    ('Site\tRate\n1.000000000002\t1\n2\t2\n', 'Invalid Site'),
    ('Site\tRate\n1\t1_0\n2\t2\n', 'site-rate value'),
    ('Site\tRate\tC_Rate\n1\t1\tinf\n2\t2\t0.5\n', 'categorized'),
])
def test_read_rate_rejects_malformed_table_before_setting_rates(tmp_path, data, cause):
    rate_file = tmp_path / 'bad.rate'
    rate_file.write_text(data)
    g = dict(path_iqtree_rate=str(rate_file), num_input_site=2)
    with pytest.raises(ValueError, match=cause) as error:
        parser_iqtree.read_rate(g)
    assert str(rate_file) in str(error.value)
    assert 'iqtree_rate_column' not in g
    assert 'iqtree_categorized_rate_values' not in g


@pytest.mark.parametrize('column', ['Site', 'Rate', 'C_Rate'])
@pytest.mark.parametrize('variant', ['exact', 'padded', 'mixed_case', 'header_only'])
def test_read_rate_rejects_duplicate_columns_before_pandas_renames_them(tmp_path, column, variant):
    rate_file = tmp_path / 'duplicate.rate.gz'
    duplicate = {'padded': f'" {column} "', 'mixed_case': column.swapcase()}.get(variant, column)
    data = f'Site\tRate\tC_Rate\t{duplicate}\n'
    if variant != 'header_only':
        data += '1\t0.5\t0.25\t1\n'
    rate_file.write_bytes(gzip.compress(data.encode()))
    with pytest.raises(ValueError, match=rf'(?i)duplicate.*{column}') as error:
        parser_iqtree.read_rate(dict(path_iqtree_rate=str(rate_file), num_input_site=1))
    assert str(rate_file) in str(error.value)


@pytest.mark.parametrize('site', ['9223372036854775807', '1e300', '-1e300'])
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_read_rate_rejects_huge_site_without_cast_warning(tmp_path, site):
    rate_file = tmp_path / 'huge.rate'
    rate_file.write_text(f'Site\tRate\n{site}\t1\n')
    with pytest.raises(ValueError, match='Site') as error:
        parser_iqtree.read_rate(dict(path_iqtree_rate=str(rate_file), num_input_site=1))
    assert str(rate_file) in str(error.value)


def test_read_rate_accepts_whitespace_padded_column_name(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\t C_Rate \n"
        "1\t0.25\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 1}
    out = parser_iqtree.read_rate(g)
    np.testing.assert_allclose(out, [0.25], atol=1e-12)
    assert g['iqtree_rate_column'] == 'C_Rate'


def test_read_rate_accepts_case_insensitive_c_rate_header(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\tc_rate\n"
        "1\t0.75\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 1}
    out = parser_iqtree.read_rate(g)
    np.testing.assert_allclose(out, [0.75], atol=1e-12)


def test_read_rate_rejects_missing_rate_columns(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\tFoo\n"
        "1\t0.5\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 1}
    with pytest.raises(ValueError, match="C_Rate"):
        parser_iqtree.read_rate(g)


def test_read_rate_uses_num_input_site_when_rate_file_has_no_rows(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text("Site\tC_Rate\n", encoding="utf-8")
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 3}
    out = parser_iqtree.read_rate(g)
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0], atol=1e-12)
    assert g['iqtree_rate_column'] is None


@pytest.mark.parametrize('mode', ['file', 'file_each'])
def test_read_rate_requires_rows_for_file_weighted_urn_with_freerate(tmp_path, mode):
    rate_file = tmp_path / 'fit.rate'
    rate_file.write_text('Site\tRate\tCat\tC_Rate\n')
    g = dict(path_iqtree_rate=str(rate_file), num_input_site=2, asrv=mode, expectation_method='urn')
    with pytest.raises(ValueError, match=r'requires site-rate rows for fitted model GY\+FQ\+R3'):
        parser_iqtree.read_rate(dict(g, substitution_model='GY+FQ+R3'))
    np.testing.assert_array_equal(parser_iqtree.read_rate(dict(g, substitution_model='GY+FQ')), [1., 1.])


def test_read_rate_accepts_header_alone_for_posterior_draws(tmp_path):
    rate_file = tmp_path / 'fit.rate'
    rate_file.write_text('# comment\n\n" Site "\t" Rate "\tCat\tc_RATE\n\n# no rows\n')
    g = dict(path_iqtree_rate=str(rate_file), num_input_site=2, asrv='file', expectation_method='urn',
             substitution_model='GY+FQ+G4', asrv_posterior_draws=5)
    np.testing.assert_array_equal(parser_iqtree.read_rate(g), [1., 1.])
    np.testing.assert_array_equal(g['iqtree_categorized_rate_values'], [1., 1.])
    assert g['iqtree_rate_column'] is None


def test_read_rate_rejects_site_count_mismatch(tmp_path):
    rate_file = tmp_path / "toy.rate"
    rate_file.write_text(
        "Site\tC_Rate\n"
        "1\t0.5\n"
        "2\t1.5\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 3}
    with pytest.raises(ValueError, match="did not match num_input_site"):
        parser_iqtree.read_rate(g)


def test_read_rate_orders_values_by_site_and_rejects_negative_rates(tmp_path):
    rate_file = tmp_path / "unordered.rate"
    rate_file.write_text(
        "Site\tRate\n"
        "2\t1.5\n"
        "1\t0.5\n",
        encoding="utf-8",
    )
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 2}
    np.testing.assert_allclose(parser_iqtree.read_rate(g), [0.5, 1.5])
    rate_file.write_text("Site\tRate\n1\t-0.5\n2\t1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="negative"):
        parser_iqtree.read_rate(g)


def test_read_rate_rejects_duplicate_or_out_of_range_site_labels(tmp_path):
    rate_file = tmp_path / "bad-sites.rate"
    rate_file.write_text("Site\tRate\n1\t0.5\n1\t1.5\n", encoding="utf-8")
    g = {"path_iqtree_rate": str(rate_file), "num_input_site": 2}
    with pytest.raises(ValueError, match="each integer"):
        parser_iqtree.read_rate(g)


@pytest.mark.parametrize('model', ['GY+F3X4', 'GY+FO', 'ECMK07'])
def test_missing_frequencies_never_replace_another_scheme_with_codon_counts(tmp_path, model):
    g = _get_base_g(tmp_path, 'IQ-TREE multicore version 3.0.1\nModel of substitution: '+model+'\n', '')
    with pytest.raises(AssertionError):
        parser_iqtree.read_iqtree(g)
