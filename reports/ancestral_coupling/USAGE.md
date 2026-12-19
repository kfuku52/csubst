# Estimating contact-adjusted ωC on a specified set of branches

[estimate.py](estimate.py) is a research command for pairwise `any2spe`.
It requires the CSUBST source environment, Python 3.11 or newer, Biopython
and IQ-TREE. The checks here used Python 3.12.15 and Biopython 1.89 with
CSUBST 1.19.14. It runs the CSUBST CLI in a temporary directory. Ordinary
`csubst search` behavior and output files are unchanged.

## Example

Run from the repository root. The first 12 PGK tips are a reproducible
example of input selection. They do not define a biological foreground.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
cp csubst/dataset/PGK.tree.nwk csubst/dataset/PGK.alignment.fa* "$work/"
grep '^>' "$work/PGK.alignment.fa" | cut -c2- | head -n 12 > "$work/focal.txt"
python reports/ancestral_coupling/estimate.py \
  --alignment_file "$work/PGK.alignment.fa" \
  --rooted_tree_file "$work/PGK.tree.nwk" \
  --iqtree_prefix "$work/PGK.alignment.fa" \
  --structure_file reports/3di_pilot_20260910/references/PGK_2X15_A/reference.pdb \
  --reference_tip Homo_sapiens_ENSG00000102144 --chain A \
  --focal "$work/focal.txt" --outdir "$work/example"
cat "$work/example/contrast.tsv"
```

The example scores 66 tip pairs after calibration on 210 other tip pairs.
Run the independent input and numerical checks with the following command.

```sh
python reports/ancestral_coupling/check_estimate.py --full
python reports/ancestral_coupling/check_estimate.py --extended
python reports/ancestral_coupling/check_site_background.py
python reports/ancestral_coupling/check_packing.py
python reports/ancestral_coupling/check_odds.py
```

This checks both tip names with a precomputed contact table and numerical
branch IDs with a PDB. It verifies input protection, sparse bands, provenance
conflicts and bit-identical pair results under the two equivalent calls.
The extended check also verifies the optional estimators below.

## Inputs

* Supply a coding FASTA alignment and a rooted Newick tree on the same
  taxa. Use the standard genetic code. Keep the same codon columns in
  the structure map and the alignment. Invariant columns are retained.
* Omit `--iqtree_prefix` to fit ECMK07+F+R4 from the alignment. For a
  single-rate fit, set `--iqtree_model ECMK07+F`. The two CSUBST runs
  reuse the same reconstruction. An existing prefix needs `.iqtree`,
  `.log`, `.rate`, `.state` and `.treefile` companions. If present, the
  CSUBST provenance sidecar is checked. Legacy inputs without it require
  the user to ensure the fit actually corresponds to the alignment and tree.
* Use either coordinates or `--contact_file reports/ancestral_neighborhood/PGK.contacts.tsv`
  with the matching alignment. A tabular input must include one row per
  contact, with columns `site_a`, `site_b` and `angstrom`. Give 1-based
  codon indices with `site_a < site_b` and distances in (0, 8] Å. Include
  local contacts too so the linear and randomized controls can identify
  mapped sites. Only contacts more than two alignment positions apart
  enter the spatial feature.
* Coordinate input supports PDB or mmCIF, including gzip, the first model
  and one author chain. A global protein alignment maps resolved Cα atoms
  to the translated reference tip. A low coverage (<80%) or identity
  (<95%) flag calls for inspection of `mapping.tsv`. No missing coordinates
  are imputed. The script does not infer interfaces or conformational states.
* Give one distinct tip name per line in `--focal` and optionally
  `--background`. Unspecified background means the other eligible tips.
  To include internal branches, supply both files with CSUBST numerical
  branch IDs and set `--labels branch_id`. Use IDs from the same analysis.
  Direct children of the root are ineligible. Each disjoint set needs at
  least one eligible pair. Mixed pairs between sets are excluded. By
  default this research command includes sisters to reproduce the
  development examples. Set `--exclude_sister_pair yes` to match the
  usual CSUBST pair filter. This removes pairs sharing an immediate
  parent from both calibration and scoring, then recomputes distance
  quartiles. Individual edges remain eligible for site-rate estimation.
* The default `--n_training nonfocal` trains the N-only site and route
  model using eligible branches outside the focal set. `background`
  restricts this to the named background. `internal` uses neither tips
  nor branches in either set. These modes concern the N-only baseline.
  The separate mixing coefficients always train on background pairs.
  The reconstructed tree, event totals and S expectations can depend on
  the focal tips. The empirical_all reference uses all eligible branches.
* `--context overlap` uses marginal ancestral amino-acid distributions.
  `--context joint` uses the shared ancestor and rate category to compute
  the posterior probability of equality for the **neighbor feature**.
  This can be more expensive. It leaves the count estimator unchanged.
* Add `--include_decay` for the earlier [site-conditioned
  fit](../ancestral_neighborhood/README.md). Five additional rows per
  baseline compare global, contact, linear and shuffled predictors and
  the joint fit of global and contact terms. The latter's first coefficient
  is for global divergence and `second` is for contact divergence. These
  decay coefficients are separate from the bounded mixing weights.
* Add `--joint_codon` for two additional [codon comparisons](../ancestral_joint/PROTOCOL.md).
  `codon_joint_observed` shares the ancestral state and category for
  observed matches, keeping expected counts unchanged. `codon_joint_both`
  also integrates predictions over the joint parent distribution. All
  other rows retain the separate-edge count convention. The same command
  can combine this option with `--context joint` and `--include_decay`.
  Computation and memory grow with the number of modeled branches and
  pair-site cells. The unadjusted rows for these two additional codon
  comparisons use different observations from the ordinary codon model.
* Use `--profile_odds` for [conditional N/S calibration](ODDS.md).
  This estimates how much of each bounded prediction to use. With
  `--include_decay` the same check is applied to the decay predictions.
  These extra estimates leave the unadjusted sum of expected N on the
  **background** unchanged. The focal sum may change. The estimated
  coefficient can be zero. Each fit is conditional on the same branch
  and site models as its proposal.
* Choose an absent output directory. Inputs are copied to private work
  space when running CSUBST. The caller's input files are never used as
  output paths. Verify `run.json` before consuming a result.

## Fixed structural background

To compare the persistent site effect against global decay, add
`--site_background --exclude_sister_pair yes` to the PDB example
above and choose a fresh output path. This enables both
`--include_decay` and `--unrounded_counts`. It needs a structure
with coordinates. The truncated contact table omits distances used in
the Gaussian weights. The study used `--context overlap`. The optional
joint context uses the corresponding posterior mismatch probabilities.

At each mapped site i, consider positions i − k and i + k for k ≥ 3.
For a pair with an observed center and both neighbors let a and b
be their Gaussian weights exp(−distance² / 128) in Å. Let L and R
denote the corresponding divergence of the parental amino-acid
distributions. Form the contrast

    z = sum((a − b) (R − L)) / (1 + sum(a + b)).

Average z across eligible **background** pairs separately at each
site. The fixed multiplier is exp(−4 times this mean). A negative
contrast increases the relative weight where the closer neighbor
is usually more divergent. Apply the tilt only to supported focal
cells. Then rescale all focal N expectations by one factor to recover
the global fit's pooled expected N. This keeps its pooled ωC unchanged.
Pair predictions, allocations within pairs and near/far ratios can move.
All unsupported sites get unit tilt before this common rescaling.

* Compare `site_background` and `site_background_swap` to
  `decay_global` in `contrast.tsv`. The swap uses one random orientation
  per site and offset, shared across branch pairs with seed 73129.
  Both methods use the same coefficient and kernel. The overall
  `abs_log_reduction` column retains the unadjusted baseline convention.
* `sites.tsv` contains one row per baseline and alignment position,
  including the number of supported training and test pairs, the
  two means, observed N and expected N under all three predictions.
  The focal support counts require training support too.
  `mapping.tsv` includes Cα coordinates for this option.
* On the two fixed rows of `coefficients.tsv`, `scale` is the final
  multiplier. `count_gain_global` and `allocation_gain_global` compare
  Poisson pair totals and conditional site allocations to global decay
  per observed N match. A positive value indicates improved score.
  A zero total of observations or unsupported positive observations
  can make a score undefined.

The [taxon check](../ancestral_taxa/README.md) used the ordinary urn
and codon models. It detected larger changes in allocation than in
the near/far contrast. The [conditional analysis](../ancestral_replication/CONDITIONAL.md)
checks what remains within similar sites. The coefficient and width
are experimental, especially for the other baseline and context options.

## Site variability and packing

Add `--site_packing --exclude_sister_pair yes` to the coordinate example,
choosing a fresh output directory. This enables `--site_background`
and its dependencies. It adds three predictions for each of the ordinary
codon and empirical_all profiles. The PGK example now has 64 focal
pairs, 204 background pairs and 54 comparisons. Do not select a method
by the near/far ratio on the focal branches.

* `packing_VA` uses the variability of parental amino acids at each site
  and the average at sequence offsets ±1 and ±2 on background pairs.
* `packing_VAP` adds the negative weighted contact number. It sums
  inverse squared Cα distances to mapped residues at sequence offsets
  of at least three. Higher P means a less densely packed environment.
* `packing_VAS` uses a fixed random permutation of this packing
  predictor. Each model has its own frozen coefficients.

All three use the same support mask and the same initial `decay_global`.
For each eligible cell, multiply expected N by the exponential of the
sum of the centered percentile ranks times their coefficients. Ineligible
cells have a log multiplier of zero before normalization. The [study
protocol](../ancestral_composition/PROTOCOL.md) defines the features,
controls, training and scope. The [coefficients](../ancestral_composition/weights.tsv)
come from 37 mammalian proteins with sister pairs excluded and the
ordinary overlap context. When reusing one of those genes, pass e.g.
`--packing_omit_gene ALDOA` to activate the option with that gene left
out. The command cannot detect related proteins or select exclusions
automatically. `run.json` records the coefficient file digest and
exclusion. Different contexts and sister inclusion are exploratory.

`packing.tsv` includes two ways to normalize the same predicted site
distribution. They have the same conditional allocation score.

* `fixed_pair_n` rescales **within each pair** to preserve every
  `decay_global` ωC. Use this column for site predictions alone.
  Values are then summed by site across the focal pairs.
* `pooled_n` uses one multiplier over **all focal pairs and sites**.
  Its pair totals appear in `pairs.tsv.gz`. Pooled ωC is preserved,
  but both individual ωC and the distance contrast can change.

The independent audit checks the ranks, linear predictors, support,
site totals and the six additional comparisons. To verify that older
results are identical, run `check_packing.py --compare OLD NEW` on two
directories containing matching PGK and PEPC subdirectories, generated
with `--site_background` and `--site_packing` respectively.

## Predicting the number of matches directly

`--pair_traits` adds six comparisons to `--site_packing` and enables
all its prerequisites. It uses the [directly fitted pair
coefficients](../ancestral_pair_traits/weights.tsv). The same
`--packing_omit_gene` selection applies to both coefficient tables.

Each row of `traits.tsv` contains the starting N expectation from
`decay_global` and four means for that branch pair. These means weight
the site ranks by the expected number of matches at each site. Unavailable
cells contribute zero to the numerator. If a pair has zero starting mass,
the means and updated expectation are also zero. For `pair_VA`,
`pair_VAP` and `pair_VAS` the [model](../ancestral_pair_traits/PROTOCOL.md)
uses the exponential of a linear combination of those means. It rescales
the totals over all focal pairs to preserve pooled ωC. Within a pair
the distribution of expected matches across sites stays unchanged.
Unlike the packing predictions, this comparison only tests **how many**
matches to expect on each pair.

`coefficients.tsv` uses the columns `packing_V`, `packing_A`,
`packing_P` and `packing_S` with status `direct` for these fits.
The audit independently reconstructs each affected pair total from
the exported means and coefficients. Check earlier settings with
`check_packing.py --compare-pairs PACKING DIRECT`, using the same
two-example folder convention. With `--exclude_sister_pair yes` the
example includes 60 comparisons. Always read the sequence and shuffled
controls alongside the structural coefficient. A coefficient learned
with the mammalian panel may transfer poorly to a different protein.

With the [enzyme inputs and fits](../ancestral_enzymes/README.md),
replay a full clade fold using a gzip-compressed mmCIF file.

```sh
python reports/ancestral_coupling/check_transfer.py "$work/fits" "$work/raw/models" "$work/replay" --gene ALDOA
```

The [check](check_transfer.py) constructs the largest within-clade fold
using branch counts alone, leaves that protein out of training, and
compares the command against the original clade pipeline for both
reference expectations. ALDOA gave 135 focal pairs and 3,031 background
pairs. The largest absolute difference in N expectations across 14
profiles was 1.95 × 10⁻¹⁶ or less. The check also verifies the observed
counts, S expectations, trait means and the provenance sidecar.

## Interpretation

`contrast.tsv` gives pooled ωC, near (Q1) and far (Q4) estimates and their
ratio for each baseline and adjustment. A positive `abs_log_reduction`
means that the ratio is closer to one than the unadjusted ratio for the
**same baseline**. This descriptor does not establish accuracy. For each
distance band `summary.tsv` gives the four count sums. Each pooled ωC
is (OCN / ECN) / (OCS / ECS). Ties at quartile boundaries stay in the
lower band. Zero pooled denominators or empty bands give NA. Any sum
below one triggers a caution, with all rows retained. Very small fractional
counts can produce unstable ratios even if many pairs are present.

`pairs.tsv.gz` retains original pair IDs, parent distances, quartiles,
the fraction of positions supported by all maps and the four counts.
Its individual ωC values use the CSUBST raw tolerance conventions,
including possible zeros or infinities. Do not average them to recover
pooled estimates.

For very small expected counts, particularly when using
`--profile_odds`, add `--unrounded_counts`. The reference searches print
17 decimal places and can turn positive means below 5×10⁻¹⁸ into zeros.
This option recomputes both N and S observations and both models'
expectations in memory. It checks all six arrays against the CLI tables
before using the unformatted values. It adds no pseudocount. Parent
distances, eligible pairs and the raw ωC tolerance are unchanged.
The run manifest records how often a count printed as zero was positive
in the combined training and focal pairs. Omitting the option preserves
the published comparisons using the original CLI tables.

The [precision checks](../ancestral_enzymes/QUALITY.md) cover three
observed cases. After preparing the enzyme fits, these can also be
verified with the research command and an independent audit of the
exported pair and aggregate values.

```sh
python reports/ancestral_coupling/check_estimate.py --tiny-counts "$work/fits"
```

| Field | Meaning |
| --- | --- |
| `codon`, `empirical_all` | CSUBST codon model and empirical_all urn. Unadjusted N predictions are checked against their CLI outputs. |
| `N_moment` | Research urn with N-only site and route training, shared second moment and empirical_all S reference. |
| `none`, `intercept` | No adjustment, or one constant multiplier matching the background pooled level. |
| `constant`, `global` | [Bounded extra agreement](PROTOCOL.md) with constant or whole-sequence context. |
| `contact`, `sequence`, `shuffle` | Cα neighbors, closest linear positions or randomized mapped positions with matching neighborhood size. |
| `preserved_contact`, `preserved_global` | Rescale the corresponding predictions to preserve the original focal sum of expected N. This leaves their near/far ratio unchanged for a single calibration. |
| `decay_*` | Optionally multiply by an exponential decay adjusted to preserve background expected mass within each site. |
| `odds_bounded_*`, `odds_decay_*` | Limit each proposed change using the background N/S odds. In `global+contact`, `global+sequence` and `global+shuffle` the coefficient interpolates from the calibrated global estimate toward the named proposal. |

`coefficients.tsv` records mixing coefficients, clipping or fallback status
and the background target. A zero coefficient leaves the expected N
unchanged. The fit assumes unit background pooled ωC when feasible.
It cannot distinguish a biological excess shared with the background
from unexplained calibration error. Inspect comparisons with global,
sequence and shuffled controls before interpreting contact effects.
For the conditional fits, `log_scale` is the applied log normalization.
`nuisance_intercept` is the fitted intercept used only when choosing
the coefficient. An impossible outcome on a structural zero or a missing
informative N or S channel gives the starting estimate for that step.

`branches.tsv` records the eligible IDs and both calibration and training
sets. `contacts.tsv` and optional `mapping.tsv` make coordinate conversion
auditable. The last file written is `run.json`, with completion status,
input and table digests, model, seed, coverage, background totals and
warnings. The command provides no significance test or site calls.

## Check a saved run

```sh
python reports/ancestral_coupling/audit_output.py "$work/example"
```

The [audit](audit_output.py) needs only the Python 3.11+ standard library.
It checks the listed output digests and independently recomputes the
pair ratios, four count sums, quartiles and near/far comparisons from
the exported rows. It also checks the disjoint branch declarations.
This establishes internal consistency. It cannot validate the original
ancestral reconstruction, focal selection or biological interpretation.
The extended test deliberately changes a count and verifies detection
both with the original digest and after recalculating that digest.
