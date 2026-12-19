# Does coefficient scale mask a useful contact term?

The [exchange fit](EXCHANGES.md) gives exactly zero weight to
contacts once whole-sequence divergence is included. A unit change
in a contact slope can produce a different change in the log odds
from a unit change in the global slope. Specifically, the archived
diagonal curvatures at zero differ between predictors. Test this
alternative explanation before interpreting the zero coefficient.
All panel results from the original fit are known. These are
exploratory sensitivity analyses.

Use the same normalized full exchange score and average over
37 training enzymes. For each competitor j in C, L, R obtain
the mean diagonal negative Hessian Hjj at zero. Transform its
predictor by sqrt(HGG / Hjj), so the local quadratic cost of a
unit change matches that of G. Keep the original G. Fit separate
two-term models on the training genes at the original common limits
of four and one. Compare three versions with the earlier exact fit.

* **Scaled** uses equal curvature and the original sum penalty.
* **Unpenalized** keeps the original coordinates with no penalty.
* **Both changes** uses equal curvature and no penalty.

Check the derivatives against the archived G-only fits and determine
whether the scaled C coefficient enters when each gene is omitted,
using the penalized objective. Fit the full coefficients without
deletions for prediction on the 30 and 35 different mammalian
proteins. Report coefficients in the original units as well as the
scale factors. Compare GC to G, GL and GR within each setting, with
the branch totals fixed. Require the gain over G to be specific to
structure, reproducible in both groups and present for both absolute
log near/far contrast and N score. Examine the four-band, N/S and
exchange scores as secondary diagnostics. Do not choose the scale,
limit or penalty from the results. Any promising setting would also
need independent testing for preservation of true contrasts.
