"""Fit a packing-dependent shrinkage target for N, then use CSUBST's urn solver."""
import numpy as np
from scipy.optimize import minimize

from csubst import empirical_urn as urn, omega


def packing_feature(values, shuffle=False):
    x = np.zeros(len(values))
    ok = np.isfinite(values)
    mapped = np.asarray(values)[ok]
    if shuffle:
        mapped = np.random.default_rng(2911).permutation(mapped)
    if mapped.size and mapped.std() > 0:
        x[ok] = np.clip((mapped.mean() - mapped) / mapped.std(), -3., 3.)
    return x


def shrink(counts, eligible, x):
    """As in fit_site_rates, use LOBO, but shrink towards exp(beta*x)."""
    baseline, w0 = urn.fit_site_rates(counts, eligible)
    if not x.any() or len(counts) < 2 or not counts.any():
        return baseline, w0, 0.
    support = eligible.sum(axis=0)
    total = counts.sum(axis=0)
    ref = np.maximum(total - counts, 0.) / np.maximum(support - 1, 1)
    ref[:, support <= 1] = 0.
    ref[~eligible] = 0.
    den = ref.sum(axis=1, keepdims=True)
    np.divide(ref, den, out=ref, where=den > 0)
    use = (counts > 0) & eligible
    y = counts[use]
    y = y / y.sum()
    row, col = np.nonzero(use)
    valid = den[row, 0] > 0
    empirical = ref[use]
    mask = eligible.astype(float)

    def objective(parameters):
        weight, beta = parameters
        v = np.exp(beta * x)
        norm = np.maximum(mask @ v, np.finfo(float).tiny)
        p = v[col] / norm[row]
        slope = x[col] - ((mask @ (v * x)) / norm)[row]
        w = np.where(valid, weight, 1.)
        pred = (1 - w) * empirical + w * p
        if (pred <= 0.).any():
            return np.inf, np.zeros(2)
        grad = -y / pred
        return -y @ np.log(pred), np.array([grad @ ((p - empirical) * valid), grad @ (w * p * slope)])

    result = minimize(objective, [max(w0, .05), .1], jac=True, bounds=[(1.e-8, 1.), (0., 2.)],
                      method='L-BFGS-B', options={'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 80})
    if not result.success:
        raise RuntimeError(str(result))
    w, beta = result.x
    if result.fun >= objective([w0, 0.])[0] or beta == 0:
        return baseline, w0, 0.
    mean = total / np.maximum(support, 1)
    prior = np.exp(beta * x)
    # Unseen sites receive just the prior. The two components have equal
    # mean on supported sites so w retains the interpretation of a mixture.
    ok = support > 0
    prior /= prior[ok].mean()
    rate = prior.copy()
    rate[ok] = (1 - w) * mean[ok] / mean[ok].mean() + w * prior[ok]
    return rate / rate.mean(), w, beta


def coincidence_factor(profile, weight, mass):
    """Dirichlet second moment divided by the squared mean, for a pair of draws."""
    p = profile / profile.sum()
    # weight = prior concentration / posterior concentration
    if mass == 0 or weight == 1:
        return np.ones_like(p)
    return 1. + np.divide((1. - weight) * (1. - p), p * (mass + 1. - weight),
                          out=np.zeros_like(p), where=p > 0.)


def predict(g, data, train, pairs, profile, factor=None):
    """Re-estimate routes after changing the site profile. Hold N branch totals fixed."""
    exposure = urn._parent_exposure(data, train, profile, data.eligible[train])
    routes = urn._route_rates(data.route_totals[train].sum(axis=0), exposure)
    ids, inv = np.unique(pairs, return_inverse=True)
    weights = np.empty((len(ids), len(profile), len(routes)))
    for i, b in enumerate(ids):
        weights[i] = (data.aa_parent[data.aa_rows[b]] @ routes) * (profile * data.eligible[b])[:, None]
    observed = data.route_totals[ids].sum(axis=(1, 2))
    totals = urn._allocate_branch_totals(weights.sum(axis=1), observed, 'N')
    local = inv.reshape(-1, 2)
    expected = np.zeros(len(pairs))
    if factor is None:
        urn._add_group_overlaps({'any2spe': expected}, local, weights, totals, g)
        return expected
    # First-order approximation for low inclusion probabilities. Apply the
    # shared moment once per matching site, after Wallenius inclusion.
    adjusted = np.zeros_like(expected)
    scale = np.sqrt(factor)
    for profile_d, draws in zip(np.moveaxis(weights, -1, 0), totals.T):
        if draws.any():
            inclusion = omega.wallenius_inclusion_profiles(profile_d, draws, g)
            expected += urn._overlaps(local, inclusion)
            adjusted += urn._overlaps(local, inclusion * scale)
    return expected, adjusted
