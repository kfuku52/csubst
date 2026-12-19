# What if the original prediction already knows the site rates?

The [frozen site weights](README.md) put more expected N at variable
sites. Test whether this helps only when some rate variation is missing.
We can compute the complete conditional distribution of an N match
at terminal sites given the ancestral codons. Define this check before
running it. It measures the conditional error of a statistical estimator.

## Design

Use the PEPC and PGK scaffolds and N rate classes of the [paired
experiment](../ancestral_transfer/PROTOCOL.md) and new seeds
710001–710064 and 720001–720064. Use the same focal tips and background
tips but exclude sister pairs from training and testing. Condition on
one draw of parental codons per replicate. Integrate terminal outcomes
with the codon transition matrices. Use the true parent distances to
form four equal-frequency bands within each protein. No ancestral
reconstruction or terminal sampling error enters this calculation.

Use two assignments of rate classes. In the original, class ranks
come from surface area on PEPC and negative contact number on PGK. In
the control, move each site's entire column of states together with
its class by a random permutation of structurally eligible sites.
This breaks the relation of rates to spatial packing while preserving
each pair's true total, the list of rate classes and the association
of the site's own divergence with its rate. Leave the other columns
untouched. Use RNG seed 900000 plus the draw number including the protein
prefix for this permutation.

For a site with true N multiplier m, compute the reference N expectation
given the parent codons using multipliers 1, √m or m. These represent
omitted, partially specified or correct rates. At the correct rates the
unmodified model must recover every pair-site mean. Give the S channel
its correct conditional mean throughout. On the background pairs fit
the usual global decay to the conditional N means. It must be zero or
predict identically at the true rates. Transfer the frozen codon
coefficients without fitting them on these proteins. Use the same
normalization over the single set of focal pairs. Compare the primary
VA, VAP and VAS and the wider and nonlinear VA and VAP with global
decay alone. VAPZ and the fixed mirrored contrast are secondary.

## Outcomes

The target ωC is one under conditional independence. Keep the S means
fixed and score the truth at each site and pair under each prediction.
Use changes in the expected log score of the pair totals and site
allocations per N match and absolute error in the near/far log contrast.
Use centered RMS on all four distance bands too. All changes relative
to an exact prediction must be nonpositive apart from rounding.
Check the joint loss directly against the full site-by-pair prediction.
Since all tilts preserve the sum of focal expected N, pooled ωC cannot
improve in this experiment. Compare both assignments of the same
replicate using 5,000 paired draws per scaffold, seed 71413. Report
separately what the full adjustment buys and what adding P buys.
These are controlled conditional codon calculations. They do not
simulate the empirical_all urn estimator or its reconstruction errors.

## Results

[Mean scores and errors](known_means.tsv) · [Paired comparisons](known_effects.tsv)

The structural increment helped the near/far comparison when none of the
rate differences were modeled. It **increased** error when the model
already incorporated half of each true log-rate difference. With the exact
rates the original expected counts were correct. Further changes could
only degrade prediction. The table gives mean absolute log near/far
error. The last column is the reduction due to adding P to VA, with a
95% paired interval over replicates conditional on the scaffold.

| Scaffold | Rates supplied | Global | VA | VAP | Increment |
| --- | --- | ---: | ---: | ---: | ---: |
| PEPC | Omitted | 0.11774 | 0.05679 | 0.04146 | +0.01534 [0.01470, 0.01597] |
| PEPC | Partial | 0.03771 | 0.02108 | 0.02966 | −0.00858 [−0.00925, −0.00791] |
| PEPC | Exact | 0 | 0.05033 | 0.05423 | −0.00390 [−0.00463, −0.00316] |
| PGK | Omitted | 0.06951 | 0.02825 | 0.01707 | +0.01118 [0.00877, 0.01346] |
| PGK | Partial | 0.02172 | 0.02626 | 0.03340 | −0.00714 [−0.00817, −0.00618] |
| PGK | Exact | 0 | 0.04492 | 0.04786 | −0.00294 [−0.00385, −0.00210] |

With partial rate information the VAP **allocation** score still exceeded
VA's by 0.00978 and 0.03369 per expected N match in PEPC and PGK. Site
prediction can improve while distance bias worsens. With rates omitted
and columns permuted, VAP lost 0.02661 and 0.02426 per match against VA,
and near/far gains were −0.00048 and −0.00007. This permutation preserves
the true pair totals. The synthetic benefit depends on the relationship
between structure and rates specified in the generator. The nominal
intervals quantify simulation variation given two particular structures.
The change in pooled ωC was zero by construction.

## Reproduction

Use the [software environment](README.md#reproduction) and coordinates
from the [earlier rate experiment](../ancestral_sidechain/RATES.md)
on macOS arm64. The directories below start empty. No new tree fitting
is needed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_composition
python "$d/check_known.py"
python "$d/known_rates.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" "$work/known.tsv"
python "$d/evaluate_known.py" "$work/known.tsv" "$work/known-summary"
```

The two validation seeds per protein used `--pilot` on both scripts and
are excluded from the 128 draws. The program checks the endpoints of the
rate interpolation against the earlier kernels, the paired totals across
assignments and the zero-shift property. The [independent tests](check_known.py)
compare score differences to normalized KL divergences and the averaged
structural contrast to a direct per-pair calculation in 32 examples.
The PEPC fits used 1,030 background and 276 focal pairs. The PGK fits
used 206 and 66.
