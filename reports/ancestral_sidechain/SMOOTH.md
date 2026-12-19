# Continuous distances at exactly matched sequence separations

A fixed contact radius ignores the ordering of distances within either
side of the cutoff. Nearby positions in the chain also tend to be close
in space. Test a continuous distance predictor that compares two
positions at **exactly the same sequence separation** from the scored site.
This is an exploratory follow-up motivated by PEPC and PGK, specified
before inspecting the aggregate across enzymes. Reuse the
[37-gene panel](../ancestral_enzymes/PROTOCOL.md), its Cα mapping and
the two [standard count models](../ancestral_enzymes/STANDARD.md).

## Predictor

For focal site i and offset k > 2, compare sites i−k and i+k. Require
all three coordinates and parental distributions at both branches for
all three sites. Let D− and D+ be the TV distances between the parental
amino-acid distributions at the two neighboring sites. Let w− and w+ be
the weights from the respective Cα distances to i. Define

    z = sum[(w− − w+) (D+ − D−)] / (1 + sum[w− + w+]).

Each sum covers all eligible offsets for that pair and focal site.
The numerator is positive if the spatially closer neighbor tends to
have a more similar ancestral distribution. Any component shared by
positions at the same sequence separation cancels. The unit of neutral
mass in the denominator downweights sites with little nearby support.
The focal residue is omitted from the TV comparison. This contrast is
zero in the absence of matched neighbors and bounded by one in magnitude.
Positions near a terminus have less support.

* Gaussian weights exp(−d²/(2h²)) with h of 4, 8 or 16 Å use all eligible
  distances. A hard-cutoff control uses weights one through 8 Å and zero
  beyond. Both use the same offsets and neutral denominator.
* The orientation control independently swaps the two weights with
  probability 1/2 at each site and offset, using seed 73129. Keep each
  swap fixed across pairs and scales. Both the distance distribution and
  the sequence separation are then unchanged. Repeat the same search
  over widths on the randomized data.
* Start from each count model's whole-sequence decay fit in the clade
  holdouts without sisters. Use [the transferred effect](PROTOCOL.md)
  B exp(γ z) with one multiplier preserving the protein's total expected
  N. Verify the starting quartiles, count sums and number of scored
  pairs against the existing sister-excluded results.

## Evaluation

For each protein fit both γ (0, 1/8, 1/4, 1/2, 1, 2, 4) and Gaussian
width on the other proteins using mean allocation score per observed N
match. Resolve ties by smaller γ then smaller width. Use a fixed 8 Å
hard-cutoff control with the same choice of γ. Fit separately by count
model. Always exclude every resampled copy of the scored gene. Use
5,000 paired draws with seed 62615 and refit both parameters within each
draw. Transfer all-pair fits to terminal pairs unchanged.

The main comparison is the gain in held-out allocation over the
randomized predictor. Also compare with global decay and the hard
cutoff. Report changes in conditional N/S odds, N count prediction and
absolute log near/far ratio. No distance contrast enters the selection.
Use PEPC and PGK only as development controls with predictions transferred
from the 37 enzymes. Check mirror symmetry, cancellation of common
distance effects, missing residues and recovery of a planted spatial
signal. These comparisons assess predictive utility of the fixed geometry.
They cannot establish the mechanism behind changes in ωC.

## Reproduction

Use the [original structures and software](README.md) together with the
[ordinary-model results](../ancestral_enzymes/STANDARD.md). The input
`standard` directories include the individual gene tables, which may
also contain the N/S follow-up. The calculation checks its unmodified
predictions against both subsets before exporting any curves. The
control run uses the same full coordinates as the side-chain analysis.

```sh
d=reports/ancestral_sidechain
python "$d/check_smooth.py"
python "$d/smooth.py" "$work/controls" "$work/standard-development" "$work/smooth-controls" \
  --controls "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz"
python "$d/smooth.py" "$work/fits" "$work/standard" "$work/smooth-curves"
python "$d/evaluate_smooth.py" "$work/smooth-curves" "$work/smooth-results" \
  --controls "$work/smooth-controls"
```

The [direct checks](check_smooth.py) compare scalar and matrix calculations.
They recover the planted 8 Å width and 0.5 slope in the presence of
pair-specific changes of scale. With only one available separation and
the two sites at 8 and 9 Å, the hard-cutoff score changes sign on
interchanging the two TV values. Missing centers, absent neighbors and
equal TV on both sides have no effect. The two development proteins had
202,174 and 39,704 eligible combinations of center and offset in PEPC
and PGK respectively. Their unmodified scores matched Q1 through Q4 on
7,545 and 1,426 scored pairs, as well as in the terminal subsets.

## Results for 37 mammalian genes

[Selected models](smooth_selected.tsv) · [Paired contrasts](smooth_contrasts.tsv) ·
[Full-panel choices](smooth_transfer.tsv)

The hard and Gaussian distances both chose a zero tilt on all 37
leave-one-gene-out training sets for both the ordinary urn and codon
models. Every prediction therefore equaled the global baseline. Among
the swapped controls, fitting all genes selected a coefficient of
0.5 at 4 Å in the codon model and zero in the urn. The Gaussian model's
codon allocation gain over this control was +0.00053 [−0.00036,
0.00190] on held-out genes. The [bounds](ALLOCATION.md) also examine
arbitrarily small positive coefficients. The [signed experiment](SIGNED.md)
separates the effect of the direction constraint from the spatial
information in the predictor.
