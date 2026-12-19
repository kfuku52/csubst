# Can the held-out structural predictions transfer to other vertebrates?

This follow-up uses the same 35 proteins as the [mammalian validation
set](../../VALIDATION.md). The mammalian results and the results for
earlier panels are known. The plan below precedes selecting these
nonmammalian sequences. This is a test in separate species with shared
genes, alignments, human structures and mapping. Keep the original five
panels as reported and count each protein only once.

* Use the [previous inclusion rule](../../../ancestral_replication/nonmammals/README.md).
  Remove the 62-species clade containing human. Require at least 20
  eligible sequences among the 38 other vertebrates, without changing
  the completeness or identity thresholds. Record every rejection.
  Verify the species independently, then refit ECMK07+F+R4 using seed
  647101 plus the zero-based position in the 96-entry screen. Check
  warnings, masked expectations and the two joint search results.
* Use the original clade splits, the fixed coefficients from the 37
  enzymes and the definitions in the [mammalian test](../../VALIDATION.md).
  Assess the empirical_all urn first and the codon model separately.
  Report the change in the mean absolute log ratio of the nearest and
  farthest distance quartiles for the contact adjustment relative to raw,
  and for the bounded addition of contacts relative to whole-sequence
  divergence. Compare direct pair-level and site-level predictions with
  and without packing. Include all four quartiles and the signed contrast.
* For the site predictions keep each raw pair total fixed. Compare
  VAP with VA and with the 199 previously defined matched permutations
  of packing. Record the number of proteins that improve, equal-protein
  means and paired protein resampling intervals. Contrast with the
  corresponding subset of mammalian proteins. Inspect sensitivity to
  minimum raw counts of one and five in all four bands. Keep a sparse
  or empty subset visible. A change in placement score by itself cannot
  justify a correction to the total.

## Selection and reconstruction

[Nine of 35 genes](manifest.tsv) retained 25–38 sequences each, with
all 38 [nonmammalian species](taxa.tsv) represented at least once.
Two selections from the frozen sources were byte-identical. Independent
checks with Biopython verified tip labels, transcript and structure
identity, eligibility and exclusion of the entire mammalian clade.
Use the same [inputs, platform and software](../README.md#reproduction)
as the validation panel. The required folders are the unpruned source
cache, the locked mammalian sample and fresh working directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python reports/ancestral_taxa/select_taxa.py "$work/raw" "$work/validation-panel" \
    "$work/new-taxa" --validation
python reports/ancestral_replication/nonmammals/check_outside.py "$work/raw/hg38.100way.nh" \
    "$work/validation-panel" "$work/new-taxa" --validation
python reports/ancestral_taxa/refit_taxa.py "$work/new-taxa" "$work/new-taxa-fits" \
    --nonmammal-validation
python reports/ancestral_enzymes/fit_quality.py "$work/new-taxa-fits" \
    "$work/new-taxa-audit" --panel validation_outside --safe-refit "$work/new-taxa"
cmp "$work/new-taxa-audit/quality.tsv" "$work/new-taxa-fits/quality.tsv"
d=reports/ancestral_structure
python "$d/transfer_validation.py" "$work/new-taxa-fits" "$work/nt-scores" \
    --replay "$work/validation-fits"
python "$d/check_transfer_validation.py"
```

All [nine refits](quality.tsv) completed. The two joint searches agreed
on the 15,307 input pairs and the 577 pairs masked at the root. Each
fit had at least one very short branch. CKB had one site containing
only gaps or ambiguous characters. No nonfinite ancestral probabilities
or underflow warnings were found. Removing sisters and enforcing clade
eligibility left 10,724 pairs for evaluation. Replaying the nine
mammalian analyses reproduced all seven sets of reference predictions
and audits. A separate calculation agreed on all 1,350 summary rows,
including 90 comparisons checked by resampling genes directly.

## Results for the nine nonmammalian fits

The values below are means of per-protein absolute natural log near/far
ratios. Each protein has equal weight. Positive reductions mean less
distance dependence. Intervals use 10,000 paired protein resamples.

| Estimator | Raw | Contact | Global | Global + contact, shared limit | Reduction from adding contact to global [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Urn | 3.00542 | 2.93372 | 2.80226 | 2.81020 | −0.00795 [−0.02222, 0.00383] |
| Codon | 4.65998 | 4.59203 | 4.48283 | 4.48649 | −0.00367 [−0.01978, 0.00956] |

Contact alone improved on raw in 8/9 urn and 7/9 codon fits. The
corresponding mean reductions were 0.07170 [0.00803, 0.14521] and
0.06795 [0.00960, 0.12998]. Fixing each branch's incident expected N
total reduced those changes to 0.01709 and 0.02108. Only four genes
improved in either comparison against the matched global prediction
under the shared slope limit. Adding packing directly to the VA pair
predictor reduced the distance contrast by 0.00169 [−0.00820, 0.01142]
and 0.00441 [−0.00232, 0.01227], respectively.

Holding the **raw pair totals** fixed, the mean VAP minus VA site score
per observed N was 0.00426 [−0.03288, 0.04690] for the urn (4/9 wins)
and 0.01655 [−0.02855, 0.06862] for the codon model (6/9). Against
matched permutations the means were −0.00185 and 0.00464. The mammalian
fits of the same nine genes had mean VAP minus VA gains of 0.03014 and
0.05081. The paired nonmammal minus mammal changes were −0.02588
[−0.08030, 0.02765] and −0.03426 [−0.10390, 0.03810]. We cannot
attribute these differences to the change of taxa alone.

The [raw bands](varying_bands.tsv) show very little support in some
genes. The entire farthest band had only 1.04 × 10⁻⁶ observed N in
MAB21L1, 6.74 × 10⁻⁶ in CNOT9 and 1.06 × 10⁻⁴ in PSMA4. Requiring
all four observed and expected counts in every band to reach one left
three urn and five codon fits, with just one and four genes eligible
on both sides. At five, one and two remained, with zero and one on
both sides. The small samples and shared inputs limit interpretation.
No pseudocounts or pair-level error bars were used.

[Paired effects](effects.tsv) · [Profiles](varying_genes.tsv) ·
[Site controls](varying_positions.tsv) · [Permutation diagnostics](varying_displacements.tsv) ·
[Branch-constrained totals](margin_genes.tsv) · [Location gains](margin_sites.tsv) ·
[Constraint checks](margin_audit.tsv)
