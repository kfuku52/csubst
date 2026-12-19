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
```
