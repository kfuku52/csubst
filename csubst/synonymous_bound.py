"""Conservative OCS screening for searches with a hard lower count limit."""

import numpy as np


class FoldedOCS:
    """Reuse row sums from one immutable CSR projection of branch probabilities.

    For separate branch posteriors, OCS is the sum over columns of products
    across branches. Within each bin the product of sums contains every one
    of those products plus nonnegative cross terms. Collisions can therefore
    cost extra exact evaluations, but cannot eliminate a supported candidate.

    Only use this before a mandatory OCS cutoff. Kept combinations still need
    exact scoring. In particular, never substitute the bound for reported
    counts, or apply it to joint posteriors or unconditional site reports.
    """

    def __init__(self, projection, bins=4096):
        if projection.format != 'csr' or projection.dtype != np.float64:
            raise ValueError('Expected a float64 CSR probability projection.')
        if not isinstance(bins, int) or bins <= 0 or bins & (bins - 1):
            raise ValueError('bins must be a positive power of two.')
        self.projection = projection
        self._folded = np.empty((projection.shape[0], bins), dtype=np.float64)
        self._ready = np.zeros(projection.shape[0], dtype=bool)

    def _prepare(self, ids):
        # Only fault in the requested rows of memory-mapped projections.
        p = self.projection
        bins = self._folded.shape[1]
        for row in np.unique(ids[~self._ready[ids]]):
            start, stop = p.indptr[row:row + 2]
            values = p.data[start:stop]
            if not (values.min(initial=0.) >= 0. and values.max(initial=0.) <= 1. + 1e-9):
                raise ValueError('Invalid synonymous probability in row {}.'.format(row))
            columns = p.indices[start:stop] & (bins - 1)
            self._folded[row] = np.bincount(columns, weights=values, minlength=bins)
            self._ready[row] = True

    def could_pass(self, combinations, minimum):
        """Return a mask in input order, retaining all OCS >= minimum."""
        ids = np.asarray(combinations)
        if ids.ndim != 2 or ids.shape[1] == 0 or ids.dtype.kind not in 'iu':
            raise ValueError('Expected a two-dimensional array of integer branch IDs.')
        if ids.size and (ids.min() < 0 or ids.max() >= self.projection.shape[0]):
            raise IndexError('Branch ID out of range for the projection.')
        if not np.isfinite(minimum) or minimum < 0:
            raise ValueError('Expected a finite nonnegative OCS cutoff.')
        keep = np.ones(len(ids), dtype=bool)
        # Leave a factor of two for rounding in both sums and products.
        # Avoid screening subnormal-scale cutoffs or impractically large
        # reductions where the usual double precision error bound is loose.
        arity = ids.shape[1]
        if minimum < 1e-250 or arity > 1024 or arity * self.projection.shape[1] > 2**48:
            return keep
        self._prepare(ids)
        # Bound the two advanced-indexing temporaries to ~1 MiB by default.
        chunk = max(1, 65536 // self._folded.shape[1])
        with np.errstate(under='ignore', over='ignore', invalid='ignore'):
            for start in range(0, len(ids), chunk):
                batch = ids[start:start + chunk]
                products = self._folded[batch[:, 0]]
                for column in range(1, arity):
                    products *= self._folded[batch[:, column]]
                bound = products.sum(axis=1)
                keep[start:start + len(batch)] = ~(bound < minimum * 0.5)
        return keep
