# A further test of contact divergence and site packing

This plan precedes selection of the third set of mammalian proteins
and inspection of their alignments, structures and predictions. The
other mammalian and nonmammalian results are known. Computation of
the [reduced-alphabet contrasts](../CLASSES.md) on earlier samples has
started. No further selection or adjustment of the predictors will
use outcomes from this sample.

## Sampling

Use the next 48 low-redundancy candidates, numbers 193–240 in the
frozen [protein screen](../validation/README.md). Repeat both previous
screens and keep every earlier eligible sequence in the identity
filter, including those lacking suitable coordinates. Apply the same
exact transcript, at least 35 usable mammalian tips, <40% identity,
X-ray quality, chain mapping and Cα contact requirements. Report all
decisions. Use every qualifying protein. Do not replace a gene if
its counts are sparse or a fit has numerical warnings.

Use ECMK07+F+R4, seed 747101 plus the zero-based candidate index,
and the two ordinary joint searches. Recheck flagged likelihood
calculations with the safe option. Apply the same five clades, 15
blocks, exclusion of sisters and root-adjacent pairs, pre-rounding
counts, background normalization and full 37-enzyme coefficients.
Check the implementation against earlier genes before scoring the
new sample. The proteins share human reference coordinates as the
mapping strategy, taxa and inference software with the earlier panels.

## Comparisons to retain

* Primary distance comparison: the 8 Å contact term alongside the
  global predictor under their common slope limit versus the matched
  global predictor alone. Compare contact alone against raw, and the
  two separately bounded predictors against duplicated global as
  controls. Check both the near/far log contrast and the midrank
  [slope](../CONTINUOUS.md).
* Reduced alphabet: the [six-class replacement](../CLASSES.md) versus
  global alone, twenty-state replacement, the other six-class terms
  and scrambled letters. Keep all the single and combined controls.
* Packing: VAP against VA and VAS in both the direct pair predictor
  and the [conditional site prediction](../../ancestral_composition/FOCAL.md)
  with raw totals fixed. Use the all-position coefficients and no
  site-rate attenuation. Report changes of score per observed N.

Use the ordinary urn first and codon alongside it. Average genes
equally with paired whole-protein bootstrap intervals (seed 91183,
10,000 draws). Report all eligible genes, counts for each band,
the minimum-one sensitivity analysis and exclusions based on
numerical warnings, if any. Treat distance reduction as useful only
with supporting N prediction, improvement over the sequence controls
and preservation of known signals. Site allocation answers a separate
question and cannot support changing pair totals by itself. Report
this panel separately from earlier results, irrespective of direction.

## Sample and reproduction

The [plan](#sampling) was recorded at c12ce9e. Discovery reproduced the
first 295 decisions byte for byte. Among the [next 87](screen.tsv),
13 had no exact transcript, 20 had too few taxa and six were redundant
at 40% identity. Of the [remaining 48](manifest.tsv), 40 lacked eligible
coordinates. The eight retained proteins have 40–60 tips and 205–475
codons each. Of 2,377 sites, 2,203 had coordinates. The maps contain
6,275 contacts. Mapped identity was at least 98% and X-ray resolution
ranged from 1.8 to 3.35 Å. Repeating selection from the frozen
identifiers reproduced all eight alignments, trees and contact maps.

Use the [original input caches](../../ancestral_replication/README.md#recreating-the-sample)
and [software environment](../validation/README.md#reproduction).
The runs used CSUBST 1.19.14 at b058daa, IQ-TREE 3.1.4 and Python
3.12.15 on macOS arm64. The default reads the fixed coordinates and
transcript choices. Add `--discover` and choose a separate output
directory to repeat screening from the original UniProtKB table.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=reports/ancestral_replication
python "$d/select_proteins.py" "$work/raw" "$work/replica-raw" "$work/confirmation-panel" --confirmation
python "$d/check_selection.py" "$work/confirmation-panel" --confirmation
python reports/ancestral_taxa/refit_taxa.py "$work/confirmation-panel" \
    "$work/confirmation-fits" --confirmation --jobs 2
python reports/ancestral_enzymes/fit_quality.py "$work/confirmation-fits" \
    "$work/confirmation-safe" --panel confirmation --safe-refit "$work/confirmation-panel"
```

All eight [fit audits](quality.tsv) passed, including the model, seed,
tree score, four rates and the agreement of both searches on observed
counts. Of 38,230 pairs, the 824 with a root-adjacent branch had the
expected mask. There were no numerical underflow warnings or nonfinite
rows in the marginal state tables. No safe rerun was indicated. All
trees had some near-zero internal branches (2–17 per tree), so the
number of pairs alone can overstate the information available.

## Checks and scoring

The combined predictor reproduced the previous split membership and
pair means for every method, the class-specific site scores, the raw
quartile totals and the conditional site scores. This check used
ALDOA (4,806 pairs), FNTB (4,050) and ACADS (3,818) from three earlier
panels, with 44 profiles per protein across the two baselines. Run it
with the [distance](../CONTINUOUS.md) and [class](../CLASSES.md)
intermediate files under `$work/distance-PANEL` and `$work/classes/PANEL`.
The new panel itself needs only the audited fits and the weights in
the repository. All results use the same ancestral states and branch
splits across comparisons within a protein.

```sh
d=reports/ancestral_structure
python "$d/confirm_predictions.py" "$work/fits" "$work/check-ALDOA" \
    --check enzymes ALDOA --previous "$work"
python "$d/confirm_predictions.py" "$work/replica-fits" "$work/check-FNTB" \
    --check replication FNTB --previous "$work"
python "$d/confirm_predictions.py" "$work/validation-fits" "$work/check-ACADS" \
    --check validation ACADS --previous "$work"
out="$work/confirmation-results"
python "$d/confirm_predictions.py" "$work/confirmation-fits" "$out"
python "$d/evaluate_confirmation.py" "$out" "$out/effects.tsv"
python "$d/check_additional_tables.py" --confirmation "$out"
```

`pair` records include the scores of the fitted profiles as well as
distance summaries. The `site_*` proposals in those records can change
individual pair totals. The separate `conditional` comparisons hold
each raw total fixed and change only its distribution over sites.
Gains in the summary are positive for smaller distance losses or
higher prediction scores. Undefined comparisons are counted separately.

## Results

Both baselines retained the same 33,895 pairs. All eight proteins
passed the minimum-one rule, with minima across the [raw band
totals](bands.tsv) of 1.1504 for the urn and 5.1349 for codon.
The sensitivity analysis thus repeats the full sample. Both continuous
slopes were finite for each of the [352 profiles](genes.tsv). Direct
whole-protein resampling reproduced all [1,164 comparisons](effects.tsv)
including the [80 conditional site summaries](sites.tsv) as inputs.
The intervals are pointwise. These eight proteins give little precision
for the mean effect across proteins.

The primary comparison adds contacts to the matched whole-sequence
predictor, keeping the same upper bound on the sum of slopes.
The first four columns of numbers are means of the absolute log
near/far ratio across genes. The last column is the paired reduction
from global alone, with its 95% interval.

| Baseline | Raw | Contact | Global | Both, shared cap | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Urn | 0.26377 | 0.21437 | 0.13980 | 0.13576 | 0.00403 [−0.02815, 0.03928] |
| Codon | 0.37576 | 0.33690 | 0.28046 | 0.28937 | −0.00892 [−0.02693, 0.00564] |

Contact alone reduced the contrast relative to raw in seven urn and
six codon proteins. Adding it to global reduced the contrast in four
and three. The absolute rank slope increased on average by 0.02923
for the urn and 0.01801 for codon. With separate slope limits,
combining the predictors also gave larger contrasts on average than
using two copies of global, by 0.00704 and 0.03436.

The N count score changed by +0.00258 [−0.00328, 0.00938] for the urn
and +0.00427 [0.00103, 0.00727] for codon when adding contact to global
with a shared cap. Yet the absolute codon rank slope grew in seven of
eight genes, and the score of the locations assigned by that same
model decreased in all eight. For the six-class replacement the N
score also rose on average, by 0.00444 and 0.00243. Its absolute
near/far contrast grew by 0.00768 and 0.02201. This differs from the
[earlier panels](../CLASSES.md#results) on count prediction and
agrees on the direction of the contrast. No candidate gave consistent
improvement on both outcomes.

Adding packing to the direct pair predictor increased the contrast
by 0.01170 and 0.01253 versus VA. With each raw total held fixed,
adding packing changed the site log score per observed N by +0.00580
[−0.01109, 0.02582] and +0.00347 [−0.01708, 0.03586]. Against VAS,
which permutes packing, the gains were 0.00765 and 0.00582, again
with intervals spanning zero. The VAP gain over VA was larger in
the farthest band than in the nearest in seven genes under each
baseline. This last comparison concerns location only and is one of
many related contrasts.
