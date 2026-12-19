# Joint prediction of the sites and branch pairs of matching changes

The [conditional analysis](../ancestral_replication/CONDITIONAL.md)
found little evidence for additional site information from the mirrored
predictor once local packing and focal variability were held approximately
constant. Try using these features directly. Record the estimator and
checks **before** fitting the coefficients or looking at any effect
estimates from the [separate 30 proteins](../ancestral_replication/PROTOCOL.md).
The starting observations on the 37 and 17 genes are exploratory.

## Prediction

Use the original sister-excluded clade holdouts and ordinary codon
and empirical_all expectations with site-conditioned whole-sequence
decay. For each held-out fold, B[p,i] is the corresponding expected N
match at site i of pair p. Let x[i] be the following features, shared
by the test pairs and calculated from mapped coordinates and the
training pairs that touch neither test clade.

* V is the average parental amino-acid TV at i. A is the mean of
  available training TV averages one or two positions away in sequence.
* P is the **negative** weighted contact number, summing inverse squared
  Cα distances for residues more than two positions away. Larger values
  imply lower local packing. S permutes P among mapped positions using
  one random permutation per protein with seed 5083.
* Z is four times the average mirrored contrast at 8 Å. Zs reverses
  orientations as in the earlier experiment. A coefficient of −1
  on Z reproduces the earlier exponent −4 times the mean.

Transform V, A, P and S to within-protein percentile ranks minus 0.5,
using tied midranks on training-supported positions. Leave Z and Zs
on the stated scale. Set the entire feature vector to zero for
unsupported comparisons and individual missing predictors to zero.
Use the same mirrored-offset masks for every model. For the test
set apply

    E[p,i] = B[p,i] exp(theta · x[p,i]) / A0,
    A0 = sum(B exp(theta · x)) / sum(B).

This preserves the pooled N expectation and pooled ωC of that fold.
The relative N assigned to different pairs can change because their
site profiles differ. The S reference stays fixed. No fit uses an
interbranch distance as a predictor or minimizes the near/far difference.

## Training and frozen comparisons

Fit a separate coefficient vector per count baseline on **other
proteins**. For each training gene first cross-fit the whole-sequence
model and estimate the site features on the corresponding background
branches. Conditional on each test fold's total observed N, maximize the
change in joint log score for the positions and pairs of matches,

    sum over p,i of y[p,i] (theta · x[p,i] − log A0).

Sum over all folds, divide by each gene's total observed N mass and
average over genes. This joint change equals the log score change of
pair counts plus the conditional allocation change given each pair
total. Use a zero vector if there is no information. Set each coefficient
bound to [−log(4), log(4)] and subtract 0.0001 times half the squared
Euclidean norm from the objective to regularize weak directions. The
unpenalized Hessian is the negative sum of within-fold covariance
matrices weighted by observed mass. Collapse supported pairs by site
and all unsupported cells into one zero-feature category for fitting.
Check loss, gradients and optima independently.

Fit V, P, VA, VP, VS, VAP, VAS, VAPZ and VAPZs. Include global decay
alone and the fixed −1 coefficient on Z as controls. The primary
question is whether adding P to VA improves **pair count prediction
and the near/far contrast together**. Compare VAP to VAS, VP to V,
VP to VS and VAPZ to VAP and VAPZs. Also compare VAP with global and
the earlier fixed correction. Keep site allocation, joint score,
conditional N/S score, absolute log Q1/Q4 difference and centered
four-band RMS separate. Report mean gains per gene and paired 95%
percentile intervals using 10,000 gene draws with seed 91183.

Use 37 leave-one-protein-out fits for development. Freeze coefficients
from all 37 for the new proteins. Evaluate on the 17 nonmammalian genes
using coefficients fitted without the corresponding mammalian gene.
They are a taxon sensitivity analysis using families that informed this
design. Keep the comparison coefficients fixed in uncertainty calculations.
These intervals describe variation across test genes conditional on a
training set and do not account for coefficient re-estimation or the
shared evolutionary tree. Do not change the CSUBST defaults on the basis
of a flatter profile alone.
