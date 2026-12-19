# Learning local effects across proteins

[Protocol](PROTOCOL.md) · [Geometry](geometry.tsv) · [Development structures](development_geometry.tsv)

This study asks whether side-chain contacts predict where nonsynonymous
matches occur, conditional on whole-sequence divergence. Choose the
coefficient on other proteins, without reference to the target gene's
near/far ωC ratio. This tests whether an effect can be transferred when
individual genes have few observations. The same collection of mammalian
genes is used for training and evaluation by leaving each gene out.

## Mapping and controls

The 37 experimental chains reproduce the original Cα coordinates and
contact tables. Of 15,194 mapped positions, four lacked usable side-chain
coordinates, one in ASL and three in MAT1A. Among the remaining positions
there were 25,126 side-chain contacts, 47,636 Cα contacts and 17,890
contacts in both definitions. Thus 7,236 side-chain contacts would
be absent under the 8 Å Cα definition. The neighbor sets have structural
support under both definitions at 13,531 of 15,907 alignment positions.
Per-pair posterior and control masks can reduce this further.

[geometry.py](geometry.py) uses the minimum distance between side-chain
heavy atoms with a 4.5 Å cutoff. Glycine uses Cα. It excludes neighbors
within two positions in the sequence. At each site, the control matches
distinct residues outside both contact definitions by alignment separation
and then Cα contact degree. Across directed neighbor assignments, 64.0%
had exactly matching sequence separations. The mean absolute discrepancy
was 0.447 positions for sequence separation and 2.71 contacts for degree.

The bundled PGK structure contains backbone atoms and Cβ only. The
[original human PGK coordinates](https://www.rcsb.org/structure/2X15)
preserved all 2,149 Cα contacts and yielded 700 nonlocal side-chain
contacts. [PEPC](https://www.rcsb.org/structure/3ZGE) had 1,633. The
tables include hashes of the selected coordinates and atom identities.
One experimental conformation and incomplete side chains limit the
interpretation of the maps.

## Fit and score

[transfer.py](transfer.py) reconstructs the global-decay predictions in
the original held-out clades. It checks all pair totals and coefficients
against the independent earlier runs. The main local predictor is the
difference between mean divergence at matched noncontacts and actual
side-chain contacts. The other terms subtract each local mean from
whole-sequence divergence, excluding the focal site. Multiplying the
previous expectation by the exponential of a predictor changes relative
weights. One common factor keeps the original predicted total within
each gene. No change is made to S.

[evaluate_transfer.py](evaluate_transfer.py) learns the coefficient
on all *other* proteins by site allocation score. For each resampling
draw, omit every copy of the scored protein. Repeat the selection on
the remaining proteins, then take the paired mean score change on
the resampled genes. Ties and empty training sets select zero. Each
protein counts once in the observed average. A positive reduction in
the absolute log distance ratio means a flatter trend. No known optimum
is imposed on the real-data distance ratio.

[The analytical checks](check_transfer.py) verify the cutoff and
handling of glycine, hydrogen, ties, zero support and multiple atoms.
The matched control attains the exhaustive optimum in a small case.
All four synthetic proteins recover their generating coefficient 0.5
under exact expected allocations. Identical neighborhoods recover
zero. The results of reselecting coefficients agree with explicitly
resampling and deleting every copy of the scored gene.

## Reproduction

Use the [enzyme inputs, fits, predictions and controls](../ancestral_enzymes/README.md)
in a temporary study directory. Run from the repository root with the
same CSUBST 1.19.14 sources (b058daa), Python 3.12.15, NumPy 2.5.5,
pandas 3.1.2, SciPy 1.18.1, ETE 4.4.0 and Biopython 1.89 on macOS arm64.
The bundled fits used IQ-TREE 2.3.6 and the 37 refits used IQ-TREE 3.1.4.
Use a fresh directory for each new analysis.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
scripts=reports/ancestral_sidechain
curl -fsSL https://files.rcsb.org/download/2X15.cif.gz -o "$work/raw/models/2X15.cif.gz"
curl -fsSL https://files.rcsb.org/download/3ZGE.pdb -o "$work/3ZGE.pdb"
python "$scripts/check_transfer.py"
python "$scripts/geometry.py" "$work/raw" "$work/panel" "$work/maps"
python "$scripts/geometry.py" "$work/raw" "$work/controls" "$work/control-maps" --control-pepc "$work/3ZGE.pdb"
cmp "$scripts/geometry.tsv" "$work/maps/geometry.tsv"
cmp "$scripts/development_geometry.tsv" "$work/control-maps/geometry.tsv"
python "$scripts/transfer.py" "$work/controls" "$work/control-maps" "$work/controls" "$work/control-curves" --controls
python "$scripts/transfer.py" "$work/fits" "$work/maps" "$work/predictions" "$work/curves"
python "$scripts/evaluate_transfer.py" "$work/curves" "$work/transfer" --controls "$work/control-curves"
```

The transfer step accepts `--available` to process completed genes as
the corresponding holdouts become available. Repeat without the flag
before evaluating the full panel. The site-level arrays are reconstructed
in memory for one gene at a time.

## Transfer to held-out enzymes

[Gene scores](side_genes.tsv) · [Paired comparisons](side_contrasts.tsv) ·
[Training curves](side_training.tsv) · [Development cases](side_development.tsv)

For the matched side-chain contrast the N second-moment coefficient
was 0.125 when leaving out 23 proteins and zero for the other 14.
All 37 codon holdouts chose zero. Relative to global decay the N
second-moment allocation gain was −0.00048 [−0.00066, 0.00042] per
observed N match. The decrease in absolute log near/far ratio was
−0.00031 [−0.00146, 0.00034]. Comparing side-chain neighbors directly
to whole-sequence divergence yielded allocation gain −0.00006
[−0.00085, 0.00047] and a near/far reduction of +0.00070 [−0.00032,
0.00197]. Thus the different definition of contact gave no dependable
improvement on the primary comparisons. The intervals incorporate
reselection of the coefficient on each resample.

[Continuous distances](SMOOTH.md) allow exact matching on sequence
separation. [Analytic bounds](ALLOCATION.md) check improvements between
the evaluated grid points. [Signed coefficients](SIGNED.md) distinguish
a site's usual local variation from changes specific to the pair of
interest. They give different predictions for where the N matches
occur, with little effect on the near/far contrast.
