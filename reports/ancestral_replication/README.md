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
python reports/ancestral_enzymes/check_marginals.py "$work/replica-fits" --gene DDX39B
```

The `--available` option computes intermediate tables for completed
fits without aggregating across proteins. After the last fit, use
`--resume` on the same source and cache to finish and evaluate the
complete panel. Neither option is required for a run from scratch.
The [conditional controls](CONDITIONAL.md), [fitted site models](../ancestral_composition/README.md)
and [direct pair estimators](../ancestral_pair_traits/README.md) reuse
the same ancestral estimates and branch partition. A further
[disjoint taxon check](nonmammals/README.md) excludes the mammalian
sequences.

## Replication results

The 30 proteins yielded 122,864 clade-assigned non-sister branch pairs.
All 494 paired comparisons had 30 defined gene values. The primary
metric is the mean of the absolute log ratio of near to far ωC across
genes. Lower values indicate a smaller distance dependence. Each
quartile estimate uses the four count sums in that gene. The table
uses the [matched coverage](../ancestral_enzymes/SLOPES.md) of the
original contact, sequence and shuffled neighborhoods.

| Baseline | Raw | Contact | Global | Both | Decrease vs global [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empirical_all urn | 0.5613 | 0.5272 | 0.4523 | 0.4332 | 0.0191 [0.0056, 0.0367] |
| Codon | 0.5977 | 0.5616 | 0.4525 | 0.4377 | 0.0148 [0.0040, 0.0264] |

The decrease from adding contact was positive in 22 of 30 genes
under each estimator. With both branch lengths at least 1/L, 101,740
pairs remained. The decreases were 0.0218 and 0.0150. The all-edge
four-band RMS fell by 0.00622 and 0.00362. However, under the urn, the
N count score changed by 0.00155 [−0.00111, 0.00489] and the conditional
N/S score by 0.00134 [−0.00112, 0.00444] per observed N match. The
allocation score fell by 0.00561 [0.00252, 0.00932]. Codon likewise
showed uncertain count and odds changes and poorer allocation.

### Is the improvement specific to contacts?

With two separately bounded coefficients, the model can assign twice
the total slope of a one-predictor model. The following comparisons
measure the decrease in absolute log near/far contrast relative to
global decay. Each uses the same pairs and clade splits.

| Additional predictor and constraint | Urn [95%] | Codon [95%] |
| --- | ---: | ---: |
| Copy of global, separate bounds | 0.0487 [0.0183, 0.0822] | 0.0373 [0.0008, 0.0752] |
| Contact, common bound | −0.0008 [−0.0056, 0.0039] | −0.0027 [−0.0092, 0.0035] |
| Contact, fixed total slope | −0.0043 [−0.0083, −0.0004] | −0.0039 [−0.0090, 0.0002] |

Against the shuffled-neighbor version at a common bound, the urn
contact gain was 0.00046 [−0.00631, 0.00790]. Against linear neighbors
it was 0.00628 [0.00007, 0.01368]. Neither comparison against global
alone or shuffled neighbors supports attributing the primary reduction
to contact geometry. The [all-position comparisons](../ancestral_composition/ALL_SITES.md)
also remove the dependence of the sequence-only controls on coverage.

### Predicting which sites carry matching events

Using the background average of the 8 Å mirrored contrast at −4,
the mean conditional allocation score improved for 22 genes under
each baseline. The gains were 0.00415 [0.00077, 0.00765] under the
urn and 0.00528 [0.00162, 0.00913] under codon. Against the fixed
orientation swap the corresponding advantages were 0.00937 and
0.01125, each positive in 24 genes. The primary urn improvement in
absolute log near/far contrast from this site adjustment was only
0.00019 [−0.00141, 0.00191]. [Conditioning on site variability and
packing](CONDITIONAL.md) largely removed the allocation advantage.

## Fit checks

The [30 fit audits](quality.tsv) cover 139,594 pairs, including 3,054
with intentionally masked expectations at root-adjacent branches.
Replay verified identical diagnostics. Twenty-eight fits reported
near-zero internal edges. DDX39B had 55 underflow warnings, all after
the best score, and all 23,540 marginal probability rows contained
nonfinite entries. A [safe refit](safe.tsv) left these warnings and
the count tables unchanged. Separate substitutions of external
probabilities and site rates on copies gave exactly the same two
5,446-row tables and four projected arrays in the joint analysis.
[Removing DDX39B](sensitivity.tsv) yielded urn gains of 0.0197 with
separate bounds and −0.00084 with a shared bound.

The [unrounded diagnostics](diagnostics.tsv) found a maximum difference
below 2.4 × 10⁻¹⁴ from the printed counts. They recovered 3,045 positive
observed N and 268 positive observed S counts at printed zero, plus
1,909 positive urn N expectations and 63 positive urn S expectations.
No positive observed S had a zero expected S under the urn.

[Per-gene results](genes.tsv) · [Paired contrasts](contrasts.tsv) ·
[Eight genes outside mammals](nonmammals/README.md)
