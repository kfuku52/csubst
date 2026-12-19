# Is it the location of the rate classes?

The [known-state study](RATES.md) obtained a negative spatial effect when
the model ignored site rates even under independence. To test the role of
their location, keep this particular scenario, predictor and coefficient
grid fixed. Specify the following exploratory paired check before running
the permutations.

Use the same 64 ancestral draws per protein. Permute **whole site
histories**, including their true rate class, across positions with Cα
coordinates. Hold the coordinates and all unmapped sites fixed. One
permutation moves every parental state, the true expected outcome and the
omitted-rate prediction together, identically on all branches. Therefore
each pair's original N and S expectations, the unadjusted near/far error
and the global distribution of site rates must stay constant. Compare two
permutations with the original layout.

* Shuffle freely across mapped sites. This breaks the link between
  rates and position.
* Shuffle only within the same true rate class. This keeps the link
  between rates and position but rearranges the individual realizations.

Use a fresh permutation for each seed and condition, initialized by the
ancestral seed and 32918. Record the uncentered allocation slope, the
coefficient learned from the background pairs, held-out gains and reduction
in absolute log distance error. Verify the unpermuted values against the
earlier run. Use 5,000 paired draws of whole replicates with seed 89713.

For a direct check, compute the **exact mean slope over all permutations**
of each type. Write z = D Mᵀ for the parental mismatch matrix D and fixed
matched weights M. The derivative is the inner product of z with the
allocation residual R. For positions i and j in different shuffle groups,
average R[:,i] D[:,j] over all cross-group assignments. In the same group
use distinct assignments without replacement, because M has zero diagonal.
For a single shuffle group this expectation is constant across all
oriented offsets. The zero row sums of M imply an exact mean slope of
zero for the free shuffle. The within-rate mean measures the part retained
by the geometry of the rate classes alone. Verify these identities with
exhaustive permutations on a small matrix. This argument is for slopes
at zero. It does not imply zero expected gain after coefficient selection.

## Result

Keeping the rate classes in place retained nearly all of the negative
slope. Breaking their association with location eliminated it in
expectation and removed the apparent benefit on the near/far contrast.
The unadjusted absolute log errors stayed at 0.11944 for PEPC and
0.06827 for PGK. These simulations have no dependence on neighbors.

| Protein | Arrangement | Exact mean slope | Sampled slope | Reduction in absolute log error |
| --- | --- | ---: | ---: | ---: |
| PEPC | Original | −0.007627 | −0.007627 | +0.04316 |
| PEPC | Within rate class | −0.007642 | −0.007494 | +0.04455 |
| PEPC | Unrestricted | 0 | −0.000173 | −0.00044 |
| PGK | Original | −0.010956 | −0.010956 | +0.03130 |
| PGK | Within rate class | −0.010532 | −0.010161 | +0.02841 |
| PGK | Unrestricted | 0 | +0.000221 | +0.00033 |

The within-rate minus original differences in error reduction were
+0.00139 [−0.00240, +0.00499] for PEPC and −0.00289 [−0.00764, +0.00144]
for PGK. The unrestricted minus original differences were −0.04360
[−0.04641, −0.04085] and −0.03097 [−0.03531, −0.02656]. These intervals
cover sampling of ancestral states and the chosen random permutation
within each draw. Only the slope column labeled exact averages over
**all** permutations for each draw. Its unrestricted values differ from
zero by less than 1e−15 from rounding. The original layout has only the
identity permutation.

This establishes a source of confounding in the simulated setup. It
does not establish the cause of a particular slope on reconstructed
states or rule out interactions in real proteins.

## Reproduce

Continue in the same environment as the [known-rate experiment](RATES.md#reproduction).
The [script](permute_rates.py) checks 720 unrestricted and 12 grouped
permutations exactly on a small problem and reproduces every original
score before analyzing its two permutations. The [table](permutations.tsv)
contains single means where the control is zero, and paired differences
elsewhere.

```sh
python "$scripts/permute_rates.py" "$work/3ZGE.pdb" "$work/raw/models/2X15.cif.gz" \
  "$work/rate-full.tsv" "$work/permutation"
cmp "$scripts/permutations.tsv" "$work/permutation/permutations.tsv"
```
