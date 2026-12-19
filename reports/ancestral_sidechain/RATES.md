# Can omitted site-rate variation reverse the structural predictor?

The [development examples](SIGNED.md) indicate that sites with more
ancestral disagreement in their nearby residues can accumulate more N
matches. A possible explanation is a spatial association between
site-specific rates. A distinct possibility is genuine dependence on the
state of a neighboring site in the two parental sequences. Use matched
simulations with known parents to ask which patterns this diagnostic
can distinguish. Define this check before running it.

## Generating models

Use 64 fresh draws of internal states per protein on the
[paired scaffolds](../ancestral_transfer/PROTOCOL.md), PEPC seeds
610001–610064 and PGK seeds 620001–620064. Keep the four N rate classes
and the fixed terminal branches. Condition on the sampled parental codons
and integrate the terminal outcomes using the [earlier exact
kernels](../ancestral_coupling/oracle.py). Include the same focal and
background terminal pairs for all comparisons.

* The independent model uses the true site classes with no spatial
  dependence between destinations.
* The random model adds a 20% probability of the shared-quantile
  component when the two parental amino acids agree at a uniformly
  chosen nonlocal mapped site. Average over the possible drivers.
* The spatial model uses the same component but draws its driver from
  nonlocal Cα contacts within 8 Å. As in the paired panel, both models
  are independent at sites without a nonlocal contact.

For each generating model use two reference predictions. The first
uses the true site rates. The second gives **all** terminal sites rate
multiplier one while retaining exactly the same true parent codons.
To isolate spatial specificity from the strength of the coupling, both
references use the random-driver expectation in the random and spatial
models. Use the uncoupled prediction in the independent model. The
reference S counts equal their true means. With the right rates the
independent and random expectations must be exact.

## Checks

Treat each known amino-acid state as a point mass, so the TV in the
[continuous mirrored contrast](SMOOTH.md) is a mismatch indicator. Fix
the Gaussian width at 8 Å. Compare the uncentered predictor, its mean
on the background pairs and the residual after subtracting that mean.
Use the same three predictors under the orientation swaps. Report the
derivative at zero of the normalized allocation gain on the focal pairs.
Its sign determines which direction improves the score locally.

For a second check, choose the signed coefficient from the [original
grid](SIGNED.md) maximizing expected allocation score on the background
pairs within each replicate. Use only the reference predictions and
the chosen coefficient on focal pairs, preserving the sum of predicted
N there. Evaluate conditional allocation gain per expected N match,
count gain and the reduction in absolute near/far log error. The target
is one in all bands. Use 5,000 paired draws of entire replicates with
seed 65421. Compare true and omitted rate classes on each replicate,
and the spatial and random models on identical states. Do not refit
on the amount of distance correction. A difference in the derivative
can explain a sign reversal in this experiment. It cannot identify its
cause in the empirical data. The experiment has neither ancestral
reconstruction error nor terminal sampling noise.

## Results with the original site classes

The direction can reverse. With a spatial driver and correct rates, the
uncentered predictor selected a positive coefficient in all 64 draws per
protein. When the rates were omitted, it selected a negative coefficient
in **every** draw, including under independence. Here negative means
more N matches where the closer neighbor has more disagreement. This
orientation can arise in the absence of a dependence between outcomes
at different sites.

Results below use the uncentered predictor. Allocation is the change in
natural log score per expected N match, multiplied by 1,000. Reduction
is the decrease in absolute log near/far error, in natural log units.
The intervals describe paired differences from a correctly predicted
independent or random-driver model with zero gain in every replicate.

| Protein | True model | Rates in prediction | Initial slope | Allocation × 1,000 | Reduction [95% interval] |
| --- | --- | --- | ---: | ---: | ---: |
| PEPC | Independent | Omitted | −0.00763 | +14.42 | +0.0432 [0.0403, 0.0459] |
| PGK | Independent | Omitted | −0.01096 | +30.37 | +0.0313 [0.0273, 0.0351] |
| PEPC | Spatial | Known | +0.00084 | +0.159 | −0.0033 [−0.0037, −0.0029] |
| PGK | Spatial | Known | +0.00089 | +0.238 | −0.0007 [−0.0013, −0.00009] |

When the rates were omitted under independence, subtracting the mean
at each site reduced the initial slopes to +0.00044 in PEPC and
−0.00008 in PGK. The corresponding changes in distance error became
unfavorable (reductions −0.0039 and −0.0043). The mean alone improved
allocation more than the full predictor but barely reduced distance
error (+0.0021 for both proteins). The fitted coefficient for the mean
alone reached −4, the grid boundary, in all those draws. Treat this as
evidence about direction only. The allocation, count and distance
criteria measure different properties.

This check is conditional on known parental codons. Even the omitted-rate
model is given exact S means and information about the type of coupling.
True rates depend on solvent exposure in PEPC and contact number in PGK.
An omitted fixed rate profile is one *possible* source of apparent
structural effects. These results cannot quantify its contribution to
the observed trends on reconstructed branches.

## Reproduction

Use the structures, environment and working directory in the
[side-chain study](README.md#reproduction). The known-state experiments
require no IQ-TREE refit. Use a new output directory for each run.

```sh
scripts=reports/ancestral_sidechain
python "$scripts/check_rates.py"
python "$scripts/rate_oracle.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" "$work/rate-full.tsv"
python "$scripts/evaluate_rates.py" "$work/rate-full.tsv" "$work/rate-summary"
cmp "$scripts/rate_means.tsv" "$work/rate-summary/means.tsv"
cmp "$scripts/rate_contrasts.tsv" "$work/rate-summary/contrasts.tsv"
```

[The implementation check](check_rates.py) tests 18 known tilts including
zero, negative and positive effects. It uses direct normalized probabilities,
a finite-difference slope, Poisson count scores and the two N/S ratios.
For each protein the first simulated draw also checks the matched predictor
against the original implementation and the allocation gains against a
separate scorer. All 4,608 rows went into the [means](rate_means.tsv) and
[paired contrasts](rate_contrasts.tsv). The two exact-reference settings
have zero improvement, and the slope identity (raw equals centered plus
background) holds for every draw and both orientations.
