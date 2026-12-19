# Does the position of a tightly packed residue matter?

The [unrestricted analysis](ALL_SITES.md) found improved prediction
of where matches occur in the 30 additional proteins. There was little
change in the dependence of ωC on interbranch distance. The VAS control
learns coefficients using a single reshuffling of packing. Those
coefficients can ignore the shuffled column. Here we examine the
importance of **where** the original VAP model uses its structural
information. This is an exploratory sensitivity analysis, defined after
examining the all-site results and before running the new controls.

## Quantities to keep fixed

Use all four panels, both count baselines, the non-sister clade splits
and the frozen all-site coefficients. Exclude the corresponding
mammalian enzyme from training in both enzyme panels. Keep V, A,
background global decay, the supported cells, the coordinates with
missing mapping and all normalizations unchanged. Compare the
unmodified VAP predictor and replacements for P using exactly the
same three coefficients. Compare both with the corresponding VA
reference, which retains its own two coefficients.

1. For the direct pair predictor, measure reductions in absolute
   log near/far contrast and centered log RMS across the four bands.
   Also compare prediction of N totals and the conditional N/S score.
2. For the site predictor, condition on the observed N total in each
   pair and measure the change in site allocation log score per N
   match. Repeat starting from raw expectations in place of the global
   profile. This checks how much depends on the preceding decay fit.
   The same coefficients are used in this extrapolation. Normalizing
   the tilted expectations to the input N total in each pair leaves
   every ωC unchanged.

For the 30 additional mammalian proteins under the empirical_all urn,
focus on the near/far comparison for direct prediction and the site
allocation comparison after global decay. Keep the codon baseline
alongside. The question is whether the correct positions help relative
to comparable sequence positions and also relative to VA itself.

## Matched positions and controls

For each protein generate 199 sets of random priorities over the
alignment and 199 uniform random numbers from a stream specific to
its panel and gene (seed 44681 with a stable SHA-256 identifier).
Reuse these draws across all folds, both baselines and both
objectives. In each fold restrict the changes to positions with
mapped Cα and background support. For each draw use three controls.

* Reassign P by ordering the positions on their random priorities.
* Rotate P in the observed sequence order by a uniformly selected
  nonzero offset among eligible positions. This retains runs of
  similar packing values in this compressed order, up to a wrap.
* Order by random priorities within strata given by the decile of
  the centered V rank and the quartile of the centered A rank.
  Use bins closed at their lower rank edge and keep ties together.
  A missing neighbor average retains its neutral rank. Retain singleton
  strata and report the fraction of eligible positions with a changed
  P and mean absolute rank change, pooled over folds for each gene.

Average the 199 control scores per gene before estimating paired mean
advantages with 10,000 whole-gene bootstrap draws (seed 91183). Report
the central 95% of panel means across the randomizations separately.
Use common finite support and report undefined cases. Preserve all
genes and the original metrics alongside these results. The controls
do not assume exchangeability of biological sites and give no formal
permutation p-value. Different folds can have different mappings of
the same random order because background eligibility and ranks vary.
Residual variation within a stratum can still explain a gain.

## Results

The correct locations consistently helped to predict **which sites**
show matching changes. The corresponding effect on the distance
contrast of ωC was small and varied across proteins. The table shows
the advantage over the matched within-stratum control. Each gene
contributes one paired difference from the mean of its 199 controls.
The intervals reflect resampling of genes. Positive values favor the
real positions.

| Panel | Baseline | Site allocation after global | Improved | Direct near/far reduction |
| --- | --- | ---: | ---: | ---: |
| 37 mammalian enzymes | Urn | 0.01094 [0.00374, 0.01785] | 26/37 | 0.00164 [−0.00565, 0.00852] |
| 37 mammalian enzymes | Codon | 0.01122 [0.00290, 0.01961] | 25/37 | 0.00105 [−0.00263, 0.00490] |
| 17 nonmammalian enzymes | Urn | 0.01613 [0.00755, 0.02434] | 14/17 | 0.00132 [−0.00359, 0.00685] |
| 17 nonmammalian enzymes | Codon | 0.02574 [0.01566, 0.03555] | 15/17 | 0.00049 [−0.00380, 0.00404] |
| 30 other mammalian proteins | Urn | 0.01992 [0.01174, 0.02870] | 24/30 | 0.00277 [−0.00362, 0.00896] |
| 30 other mammalian proteins | Codon | 0.02480 [0.01297, 0.03848] | 23/30 | −0.00162 [−0.00508, 0.00158] |
| 8 other nonmammalian proteins | Urn | 0.02308 [0.00701, 0.03941] | 6/8 | −0.00323 [−0.00925, 0.00205] |
| 8 other nonmammalian proteins | Codon | 0.03555 [0.01410, 0.06019] | 7/8 | −0.00298 [−0.00616, 0.00067] |

On the 30 additional proteins, the matched control changed 87.4% of
eligible packing ranks by a mean absolute 0.2691 including unchanged
positions. The other controls changed 99.7% and 100% respectively.
The allocation gains over unrestricted shuffling were 0.02786 and
0.03396 for the urn and codon. Against rotating positions the gains
were 0.02776 and 0.03355. Across the 199 matched layouts for the same
genes, the central 95% of mean allocation changes was [0.01431, 0.02526]
and [0.01778, 0.03143]. For near/far it was [0.00038, 0.00544] and
[−0.00345, 0.00020]. These ranges describe sensitivity to the control
used for the same proteins. The gene intervals above are wider.

Mean direct N count gains over the matched randomization were 0.000728
[0.000005, 0.001520] and 0.00028 [−0.00021, 0.00081]. Compared with
VA itself, [neither interval excluded zero](ALL_SITES.md#held-out-performance).
A fixed coefficient on a scrambled predictor can hurt the controls.
Both the VA comparison and the location comparison matter.

Starting from **raw** expected N, the real site predictor still gained
0.01974 [0.01158, 0.02855] and 0.02479 [0.01296, 0.03849] over the
matched layouts. Its gain over VA was 0.01713 [0.00498, 0.02991] and
0.01949 [0.00468, 0.03597]. This motivates separating a prediction
of sites from any modification of the pair's ωC.

## Reproduction

Use the four [fitted samples and software](SHRINKAGE.md#reproduction).
Run from the repository root. The [independent checks](check_positions.py)
recompute 280 individual prediction columns, check empty and singleton
supports and verify the two resampling intervals on incomplete data.
The [batched calculation](position_controls.py) compares the unmoved
locations with the saved allocation gains and all four pair metrics
for each gene and baseline. The [summary](evaluate_positions.py)
requires these comparisons again and verifies the source fingerprint.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_positions.py"
python "$d/position_controls.py" "$work/fits" "$work/other-fits" \
    "$work/replica-fits" "$work/outside-fits" "$work/positions"
python "$d/evaluate_positions.py" "$work/positions" "$work/positions-summary"
```

[Per-gene metrics](position_genes.tsv) · [Paired changes](position_effects.tsv) ·
[Movement of packing ranks](position_displacements.tsv)
