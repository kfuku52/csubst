# A separate mammalian protein panel

[Study plan](PROTOCOL.md) · [Selection order and exclusions](screen.tsv) ·
[Final identifiers and digests](manifest.tsv)

The input study used the original [UCSC CDS and tree](../ancestral_enzymes/README.md),
[UniProtKB](https://www.uniprot.org/), [PDBe SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/)
and [RCSB coordinates](https://www.rcsb.org/). The new sample shares
mammalian taxa with the enzyme panel. Its 30 proteins have 41–62 tips
(median 54), 212–500 codons (median 348) and 30,272 nonlocal Cα contacts
in total. The least complete structure covered 80.7% of the human sequence,
and mapped identity was at least 99.48%. The original enzyme and PGK
genes were excluded before testing. A sequence identity screen cannot
exclude all homology.

The UniProt query returned 3,761 entries. There were 3,715 eligible
sequences and 3,153 with an exact human CDS match. In the prespecified
order 153 entries were considered to find 96 passing sequences. Of the
57 excluded, 24 lacked an exact match, 27 had fewer than 35 eligible taxa,
and six reached the identity threshold with an earlier sequence.
Thirty candidates had qualifying experimental coordinates. All 30 were
retained. No test of ωC or the abundance of substitutions entered these
decisions.

## Recreating the sample

Use the same [environment](../ancestral_enzymes/README.md#reproduce-the-inputs)
with CSUBST 1.19.14 Python sources at b058daa, Python 3.12.15, NumPy
2.5.5, SciPy 1.18.1, pandas 3.1.2, Biopython 1.89, ETE 4.4.0 and
IQ-TREE 3.1.4 on macOS arm64. Run from the repository root. A new
cache can be used to reproduce the selected identifiers. The two UCSC
input checksums, transcript and alignment checks, model coordinate and
contact hashes and the complete manifest must match.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
d=reports/ancestral_replication
python "$d/select_proteins.py" "$work/raw" "$work/replica-raw" "$work/replica-panel"
python "$d/check_selection.py" "$work/replica-panel"
python reports/ancestral_taxa/refit_taxa.py "$work/replica-panel" "$work/replica-fits" --replication
```

Initial discovery used the first command with `--discover` and an empty
output directory, reusing the original reference cache. The SHA256 of
the UniProt response was
`2ef65f603177871c094729187024ea45cb03a1fffc6ee16c739aa1c3f40ce3ab`.
The public query and structural rankings can change. Use the locked
inputs for reproduction. The independent alignment check translates
the selected CDS, verifies the sequence filters, reconstructs
inter-residue distances and checks the map against the saved contacts.

A separate run using the locked manifest yielded byte-identical
trees, coding alignments, mapped coordinates and contact tables for
all 30 proteins. The original mammalian and nonmammalian panels still
use the original gene order for their seeds.

## Reproducing the comparisons

Use the fixed inputs and commands above, including the fit checks on
all retained genes. The [replication script](replicate.py) verifies
each gene's seed against its original ordinal, checks unrounded
projections and reconstructs the clade holdouts. The second command
can additionally repeat any flagged IQ-TREE runs with safe likelihood
calculations.

```sh
python "$d/replicate.py" "$work/replica-fits" "$work/replica-scores" "$work/replica-summary"
python reports/ancestral_enzymes/fit_quality.py "$work/replica-fits" "$work/replica-audit" \
  --panel replication --safe-refit "$work/replica-panel"
```

The `--available` option computes intermediate tables for completed
fits without aggregating across proteins. After the last fit, use
`--resume` on the same source and cache to finish and evaluate the
complete panel. Neither option is required for a run from scratch.
The [conditional controls](CONDITIONAL.md), [fitted site models](../ancestral_composition/README.md)
and [direct pair estimators](../ancestral_pair_traits/README.md) reuse
the same ancestral estimates and branch partition. A further
[disjoint taxon check](nonmammals/PROTOCOL.md) excludes the mammalian
sequences.
