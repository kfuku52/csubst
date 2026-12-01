"""Integer text must survive parsing without a lossy float intermediate."""

import pandas as pd

from csubst import parser_uniprot, structure_coordinates


def test_external_site_identifiers_preserve_exact_text():
    text = "+9223372036854775807.0"
    assert parser_uniprot._parse_positive_site(text) == 9223372036854775807
    df = pd.DataFrame({"codon_site_pdb_obj_A": [text]})
    assert structure_coordinates.residue_labels(df, "obj_A").tolist() == ["9223372036854775807"]
