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
