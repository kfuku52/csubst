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
