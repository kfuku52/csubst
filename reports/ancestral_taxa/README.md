# Refitting the same proteins without mammalian tips

[Protocol](PROTOCOL.md) · [Decisions](manifest.tsv) · [Taxa passing each sequence filter](taxa.tsv)

The human-aligned coding positions and structures are shared with the
[37-enzyme study](../ancestral_enzymes/README.md). The fitted observations
and trees use disjoint tips. Seventeen genes retained 20–37 nonmammalian
sequences each (median 29), and the remaining 20 fell below the minimum
of 20 eligible sequences. This selects relatively conserved proteins.
The two panels also differ in taxonomic coverage, divergence, amount
of missing sequence and the likely fit of a human reference structure.
Any comparison is conditional on these 17 families.

## Preparation

Use the same reference data, CSUBST 1.19.14 code at b058daa and environment
as the [initial study](../ancestral_enzymes/README.md#reproduce-the-inputs)
on macOS arm64, with IQ-TREE 3.1.4, Python 3.12.15, Biopython 1.89,
ETE 4.4.0, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.2. Start in the
repository root. The input script checks the two UCSC digests, original
human protein matches, original mammalian alignments and coordinate hashes
before using nonmammalian sequences. It then verifies the taxon lists
and input file hashes. Two independent runs yielded byte-identical
directories, including all 17 pruned trees, coding alignments,
coordinates and contact maps. No new transcript or coordinate search
is performed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_taxa
python "$d/select_taxa.py" "$work/raw" "$work/panel" "$work/other-taxa"
python "$d/refit_taxa.py" "$work/other-taxa" "$work/other-fits"
```

Each new fit uses one thread. To continue completed genes with the same
environment, add `--resume`. Fit seeds use the original 48-candidate
list. The control with separate taxon groups uses a human-anchored genome
alignment, so a separate tree fit does not establish orthology.
