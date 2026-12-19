# Held-out proteins in nonmammalian vertebrates

[Prespecified test](PROTOCOL.md) · [All 30 decisions](manifest.tsv) ·
[Sequence inclusion matrix](taxa.tsv)

Eight of the 30 proteins have at least 20 qualifying sequences outside
the mammalian subtree. The retained alignments contain 21–35 taxa
and 318–493 codons. The union contains all 38 eligible species. Each
analysis uses the same alignment columns and the same human reference
structure as the corresponding mammalian alignment. Both gene symbols
and reference sequences differ from the 37-gene coefficient training
set. These small, relatively conserved families do not represent all
aligned proteins.

The [independent parser](check_outside.py) reads the original and pruned
trees, checks sequence identifiers and the taxon matrix, translates
every included sequence and verifies human identity thresholds. It
also checks the input hashes of the carried-over coordinates, verifies
that the structure files and maps are unchanged, and excludes mammalian
tips and training genes. Repeating selection with the locked inputs
reproduced all 34 new files and all 70 files in the original 17-gene
test exactly.

## Reproduction

Use the [additional protein selection](../README.md#recreating-the-sample)
to populate the original cache and 30 mammalian source directories.
The reference run used CSUBST 1.19.14 at b058daa, Python 3.12.15,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Biopython 1.89, ETE 4.4.0
and IQ-TREE 3.1.4 on macOS arm64.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_replication/nonmammals
python reports/ancestral_taxa/select_taxa.py "$work/raw" "$work/replica-panel" "$work/outside" --replication
python "$d/check_outside.py" "$work/raw/hg38.100way.nh" "$work/replica-panel" "$work/outside"
python reports/ancestral_taxa/refit_taxa.py "$work/outside" "$work/outside-fits" --nonmammal-replication
python "$d/compare_outside.py" "$work/outside-fits" "$work/outside-summary"
```
