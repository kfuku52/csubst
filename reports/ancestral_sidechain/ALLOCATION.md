# Could the coefficient grid miss a small positive effect?

Use this deterministic diagnostic for the [side-chain](PROTOCOL.md) and
[continuous-distance](SMOOTH.md) transfer experiments. The discrete
search extends from zero to four. A maximum at zero might conceal a
better coefficient between zero and the first positive trial. Use the
shape of the allocation score to bound the improvement **anywhere** on
this interval. Keep the original grid and all held-out estimates fixed.
The diagnostic concerns the allocation objective used for training. It
does not establish an effect on pooled ωC or a biological null.

For a given map and protein denote the allocation gain per observed
N match by g(t). Up to linear terms it is a weighted average of

    −log sum_j p_j exp(t z_j),

where p is the starting allocation among sites for a pair and z is the
local predictor in [−1, 1]. A pair's weight is its fraction of the
protein's observed N matches. Exclude an entire curve from this
diagnostic if any of its gains is undefined. For each map and baseline
check the mean of the remaining curves with equal protein weights. The
same bounds apply to each gene or any mean using fixed positive weights.

## Direction at zero

The first derivative is the difference between observed and predicted
mean z at each t. The negative second derivative I(t) is a weighted
variance of z under the tilted allocations, so 0 ≤ I ≤ 1. Its derivative
is the weighted third central moment and satisfies |I′| ≤ 2 I, because
each centered z has magnitude at most two.

Let h = 1/8, s = [g(h) − g(0)] / h and q = 2g(h) − g(0) − g(2h).
For a concave curve q is nonnegative. Integrating I twice gives

    h [g′(0) − s] = integral from 0 to h of (h−t) I(t) dt
    q = integral from 0 to 2h of min(t, 2h−t) I(t) dt.

In the ratio of these integrals, the ratio of the two integration
weights decreases in t. The function I(t) exp(−2t) also decreases, so
replacing I by exp(2t) gives a lower bound on the ratio. This follows
by averaging the product of differences of these two decreasing
functions at two independent points under the denominator weight times
exp(2t). The product is nonnegative. The opposite bound follows from
the increasing function I(t) exp(2t). Evaluating the two integrals for
these exponentials yields

    f(x) = [exp(x) − 1 − x] / [exp(x) − 1]²
    s + q f(2h) / h ≤ g′(0) ≤ s + q f(−2h) / h.

If q vanishes the derivative equals s. If the upper bound is negative,
every positive tilt worsens the same training score. This is a statement
about this finite panel. It does not imply the opposite biological effect.

## Maximum gain on the continuum

On each interval use the two adjacent secants as upper supporting lines.
At the first endpoint use the upper derivative bound above and at the
last endpoint the lower derivative bound −2. Also, since I ≤ 1, the
curve is at most the chord plus x(w−x)/2, where x is the displacement
from the left endpoint and w is the interval length. Take the smaller
of the maxima of these two bounds, then the maximum across intervals.
The best observed grid value is a lower bound. Record how many
leave-one-protein-out training panels rule out positive tilts by the
derivative check. This evaluates the discretization and does not tune
the estimator on the left-out observations.

## Reproduction and controls

Run the checks in the [transfer study environment](README.md) after
both sets of curves have been calculated. The script reads score
tables only. It needs no further inference.

```sh
d=reports/ancestral_sidechain
python "$d/check_bounds.py"
python "$d/allocation_bounds.py" "$work/control-curves" "$work/smooth-controls" \
  "$work/control-bounds.tsv" --controls
python "$d/allocation_bounds.py" "$work/curves" "$work/smooth-curves" "$work/bounds.tsv"
```

In 512 synthetic mixtures, the analytic intervals contained the directly
computed derivative and the maximum from bounded numerical optimization
including both endpoints. The [development averages](allocation_development.tsv)
over PEPC and PGK had strictly negative initial slopes for the matched
8 Å Gaussian in both models. In the ordinary urn the interval was
[−0.00819, −0.00814] and in the codon model [−0.00978, −0.00974].
These are deterministic bounds on derivatives of the observed score.
They do not quantify sampling uncertainty. For the N second-moment
estimate the side-chain neighborhood relative to global divergence
had a positive initial slope, but using matched noncontacts in place
of global divergence reversed the sign.

## Bounds on the 37-gene study

[All derivative and gain bounds](allocation_panel.tsv)

For every nonrandom Gaussian width and for the hard threshold, the
upper derivative bound was negative on the full panel and on all
37 training sets in each baseline. For the 8 Å Gaussian the full-panel
derivative is in [−0.0020572, −0.0020454] for the ordinary urn and
[−0.0018366, −0.0018249] for codon (rounded outwards). Concavity rules
out gains in the training objective by choosing a finer positive grid
for these terms. The matched side-chain predictor under the N second
moment had a positive derivative, but even its full-panel optimum
could improve the training score by at most 0.000143 per observed N
match. This is consistent with the small [transfer results](README.md).
