"""Normalize expected N on an undirected set of branch pairs at fixed branch totals."""
import numpy as np

TOL = 2.e-13


class Margins:
    """One focal set. A branch can occur on either side of a pair."""

    def __init__(self, pairs, reference):
        if (pairs.shape != (len(reference), 2) or pairs.dtype.kind not in 'iu'
                or len(np.unique(np.sort(pairs, axis=1), axis=0)) != len(pairs)
                or (pairs[:, 0] == pairs[:, 1]).any()):
            raise ValueError('Expected unique, non-self branch pairs.')
        if reference.ndim != 1 or not np.isfinite(reference).all() or (reference < 0.).any():
            raise ValueError('Invalid reference expectations.')
        self.base = reference.astype(float)
        self.keep = self.base > 0.
        labels, edges = np.unique(pairs[self.keep], return_inverse=True)
        self.size = len(labels)
        self.a, self.b = edges.reshape(-1, 2).T
        self.target = self.incident(self.base[self.keep])

    def incident(self, e):
        return np.bincount(self.a, weights=e, minlength=self.size) + np.bincount(self.b, weights=e, minlength=self.size)

    def correction(self, e, current):
        """Newton step for the marginal counts, scaling each equation by its current mass."""
        jac = np.eye(self.size)
        jac[self.a, self.b] = e / current[self.a]
        jac[self.b, self.a] = e / current[self.b]
        # Subtract before summing to keep small edges. A log-ratio
        # residual can amplify the nearly null mode of a sparse graph.
        residual = self.incident(self.base[self.keep] - e) / current
        return np.linalg.lstsq(jac, residual, rcond=None)[0]

    def balance(self, proposal):
        if (proposal.shape != self.base.shape or not np.isfinite(proposal).all() or (proposal < 0.).any()
                or not np.array_equal(proposal > 0., self.keep)):
            raise ValueError('Incompatible expectation or positive support.')
        result = self.base.copy()
        if not self.size or np.array_equal(proposal, result):
            return result, 0., 0
        e = proposal[self.keep].astype(float)
        for step in range(100):
            current = self.incident(e)
            if not np.isfinite(current).all() or (current <= 0.).any():
                raise ArithmeticError('Lost support while balancing branch margins.')
            ratio = self.target / current
            error = np.max(np.abs(1. - ratio))
            if error < TOL:
                result[self.keep] = e
                return result, np.max(np.abs(current / self.target - 1.)), step
            gap = np.log(ratio)
            # Symmetric proportional updates give a safe warm start.
            # Accelerate nearly separable graphs with marginal-count Newton steps.
            delta = gap / 2.
            if step >= 4:
                direction = self.correction(e, current)
                change = direction[self.a] + direction[self.b]
                alpha = min(1., 12. / max(1., np.max(np.abs(change))))
                while alpha > 1.e-8:
                    candidate = e * np.exp(alpha * change)
                    remaining = np.log(self.target / self.incident(candidate))
                    if np.max(np.abs(remaining)) < np.max(np.abs(gap)):
                        delta = alpha * direction
                        break
                    alpha *= .5
            e *= np.exp(delta[self.a] + delta[self.b])
            if (e <= 0.).any() or not np.isfinite(e).all():
                raise ArithmeticError('Numerical failure on a positive pair.')
        raise ArithmeticError(f'Branch balancing did not converge (relative residual {error:.4g}).')


def project(pairs, original, proposal):
    """Separate a change in the focal total from a redistribution among partners."""
    task = Margins(pairs, original)
    balanced, residual, steps = task.balance(proposal)
    total = original.sum()
    rescaled = proposal * (total / proposal.sum()) if total else original.copy()
    return balanced, rescaled, residual, steps


def divergence(b, a):
    """Poisson divergence D(b || a) on common support, including the mass difference."""
    positive = b > 0.
    ratio = a[positive] / b[positive]
    x = ratio - 1.
    # Subtracting 1 can lose precision when the ratio is very small.
    log_ratio = np.log(ratio)
    near = np.abs(x) < .5
    log_ratio[near] = np.log1p(x[near])
    return b[positive] @ (x - log_ratio)


def redistribute(pairs, group, inputs):
    """Apply each constraint within each focal fold and audit the change left over."""
    labels, assigned = np.unique(group, return_inverse=True)
    if group.shape != (len(pairs),) or (labels < 0).any() or not len(labels):
        raise ValueError('Missing focal fold.')
    groups = [np.flatnonzero(assigned == i) for i in range(len(labels))]
    outputs, audit = dict(inputs), {}
    for anchor in ['raw', 'global']:
        base = inputs[anchor]
        for name, proposal in inputs.items():
            if name == 'raw' or (anchor == 'global' and name in ['contact', 'global']):
                continue
            key = anchor + '_' + name
            balanced, scaled = np.empty_like(base, dtype=float), np.empty_like(base, dtype=float)
            errors, iterations = [], []
            for ids in groups:
                balanced[ids], scaled[ids], error, step = project(pairs[ids], base[ids], proposal[ids])
                errors.append(error)
                iterations.append(step)
            if anchor == 'raw':
                outputs['fold_' + name] = scaled
            else:
                np.testing.assert_allclose(scaled, proposal, rtol=1.e-12, atol=0.)
            outputs[key] = balanced
            original = divergence(base, scaled)
            kept = divergence(base, balanced)
            removed = divergence(balanced, scaled)
            np.testing.assert_allclose(kept + removed, original, rtol=1.e-10, atol=2.e-12 * base.sum())
            audit[key] = dict(max_residual=max(errors), max_steps=max(iterations), folds=len(groups),
                              proposed=original, retained=kept, removed=removed)
    return outputs, audit
