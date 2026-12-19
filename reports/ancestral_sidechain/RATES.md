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
