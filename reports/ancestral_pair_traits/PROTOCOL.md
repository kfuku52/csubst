# Can structural variation among likely sites predict branch-pair totals?

In the [site experiment](../ancestral_composition/PROTOCOL.md), learning
was dominated by where changes occur. The [adaptive procedure](../ancestral_composition/ADAPTIVE.md)
also found unstable pair strengths within individual proteins. Pool
information across other proteins and target the distribution of
matching changes **among branch pairs**. Specify this follow-up before
scoring it or looking at the outcome comparisons for the 30 additional
proteins. Keep the earlier analyses and the new comparison separate.

## Predictors

Use the original global-decay expectations B[p,i], count baselines,
sister-excluded clade folds and support masks of the site study. For
each focal pair p compute its expected mean site property

    x[p,k] = sum_i B[p,i] f[p,i,k] / B[p,+].

Here f contains V (training variability), A (sequence neighbors),
P (negative weighted contact number) and S (the fixed permutation of P).
These are the earlier centered ranks with zero for unavailable cells.
An empty pair has a zero vector. This is the derivative of the log pair
expectation under a site tilt at zero, up to a fold-wide constant.
It is also the expected property of a matching site, conditional on
that pair and the prediction before correction. No fitted counts or
distances from a focal band enter x. The posterior and initial rate
estimates depend on the input alignment as in the other studies.

Set the new predicted pair count to

    D[p] = B[p,+] exp(x[p] · beta) / C,
    C = sum_p B[p,+] exp(x[p] · beta) / sum_p B[p,+].

Normalize separately within each scored fold to preserve pooled ωC on
the prechosen set. The S expectation stays fixed. Within each pair
the site distribution of B is unchanged. This formula does not combine
an independent site prediction and count prediction implicitly.
The site log score is unchanged by construction.

## Coefficients and tests

Optimize the conditional count score on the other proteins. For each
gene divide the total gain across all its held-out folds by its total
observed N. Weight genes equally. Use the [same ridge](../ancestral_composition/PROTOCOL.md)
of 0.0001, now with all coefficients bounded by ±log(100), and these
models only: V, P, VA, VAP, VAS. Fit each codon and empirical_all
baseline separately. Test the stronger bound on V and A directly,
keeping the packing and permutation controls matched. No optimization
uses a near/far contrast.

Compare VAP to VA, VAS, global decay and the original fixed VAP site
estimator. Ask whether adding P improves N count and conditional N/S
odds scores as well as near/far and four-band contrasts. Evaluate support
with the same 37 leave-one-gene-out experiments, 17 taxon exclusions,
30 unseen proteins, quality subsets and 10,000 paired gene draws with
seed 91183. Reconstruct the baseline and the original fixed tilt as
controls. An apparent distance advantage in the development sample
is insufficient for adoption. In particular these are predictions of
posterior matches conditional on a pipeline and known alignments. Real
ωC is unobserved.
