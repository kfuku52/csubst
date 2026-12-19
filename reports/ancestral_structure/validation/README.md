# Thirty-five further mammalian proteins

[Plan](../VALIDATION.md) · [Screen](screen.tsv) · [Locked sample](manifest.tsv)

This sample extends the [earlier 96-candidate protein screen](../../ancestral_replication/README.md)
in the original order. Its first 153 decisions were reproduced byte
for byte. Among the next 142 entries, 22 had no exact transcript,
21 had too few qualifying mammals and three reached 40% identity to
an earlier sequence. Of the 96 remaining candidates, 35 had eligible
experimental coordinates, and all 35 were retained. The selection
uses no fitted trees, match counts or ωC estimates.

The new alignments have 35–62 mammalian tips (median 53) and 203–493
codons (median 342). There are 10,953 mapped sites out of 11,903,
with a minimum coverage of 80.2% and minimum mapped identity of
97.70%. The X-ray structures have resolutions from 1.1 to 3.4 Å.
The Cα maps have 32,832 contacts within 8 Å at sequence offsets
greater than two. Results for this sample share methods, taxa and
data sources with the other mammalian panels. Inferences across
unrelated biological contexts are limited.

## Reproduction

Use the [original source environment and caches](../../ancestral_replication/README.md#recreating-the-sample).
The frozen identifiers avoid repeating a changing database query.
The alignments and species tree are from [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/alignments/).
Discovery uses the [UniProtKB](https://www.uniprot.org/) table with the
same SHA-256 as in the initial screen and [PDBe](https://www.ebi.ac.uk/pdbe/docs/sifts/)
structure assignments. The locked procedure below needs the UCSC
inputs and retrieves the specified [RCSB structures](https://www.rcsb.org/).
To rerun discovery add `--discover` to the first command and give a
fresh output directory and the original reference caches. The stored
TSV contains only the continuation of the screen. A complete rerun from
the locked identifiers reproduced all 35 alignments, trees, coordinates
and contact maps.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_replication
python "$d/select_proteins.py" "$work/raw" "$work/replica-raw" "$work/validation-panel" --next-sample
python "$d/check_selection.py" "$work/validation-panel" --next-sample
python reports/ancestral_taxa/refit_taxa.py "$work/validation-panel" \
    "$work/validation-fits" --next-sample --jobs 2
python reports/ancestral_enzymes/fit_quality.py "$work/validation-fits" \
    "$work/validation-safe" --panel validation --safe-refit "$work/validation-panel"
python reports/ancestral_enzymes/check_marginals.py "$work/validation-fits" --gene HPRT1
```

Calculations use CSUBST 1.19.14 at b058daa with the current report
scripts on macOS arm64, Python 3.12.15, Biopython 1.89, ETE 4.4.0,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and IQ-TREE 3.1.4.

## Fit checks

All 35 [reconstruction checks](quality.tsv) passed. Of 162,019
branch pairs, 3,547 had an expected root-adjacent mask. The same
142,013 non-sister pairs passed the original clade and branch
filters for both baselines. The reported four-category weighted
mean rates ranged from 0.999845 to 1.000133. Every tree had at
least one near-zero internal edge. A near-zero edge can reduce
information about substitutions.

HPRT1 had 55 numerical underflow warnings, all after the best tree
score, and nonfinite entries in all 11,990 rows of the text file of
marginal states. Replacing the marginal states and then, separately,
the site rates in isolated copies left both CSUBST output tables
unchanged for all 5,410 pairs and reproduced the four projected
arrays exactly. The joint analyses recompute internal posteriors.
An independent [IQ-TREE safe refit](safe.tsv) had the same log
likelihood, tree length, pair distances and counts. It retained the
same warnings and nonfinite marginal rows. These files remain
unsuitable for analyses that require the text marginals. The
[main evaluation](../VALIDATION.md) includes an analysis excluding
the entire gene.

CNOT9 had finite marginals but exceptionally little information about
N matches. In the [nearest quartile](../varying_bands.tsv) the sum of
observed N was 6.74 × 10⁻⁷ over 1,256 pairs. The farthest quartile had
1.00051 over 1,254 pairs. The corresponding absolute natural log
ratios were 7.03 for the urn and 14.78 for codon. Both cases remain
in the primary analysis. Requiring a minimum of one in all 16 raw
band totals retained 26 genes for the urn and 31 for codon. A
minimum of five retained 22 and 26 respectively. Overlap among
branches makes these counts different from effective sample sizes.
