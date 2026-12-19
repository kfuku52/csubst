"""Site-conditional calibration of matched N counts with ancestral neighborhood divergence."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse import csr_matrix


def neighborhood_maps(sites, edges):
    """One contact map and two controls with the same number of neighbors at each site."""
    a, b = edges[['site_a', 'site_b']].to_numpy(dtype=int).T - 1
    if not ((a >= 0) & (a < b) & (b < sites) & (edges.angstrom > 0) & (edges.angstrom <= 8)).all():
        raise ValueError('Invalid contact table.')
    if edges.duplicated(['site_a', 'site_b']).any():
        raise ValueError('Duplicate residue contact.')
    mapped = np.unique(np.r_[a, b])
    use = b - a > 2
    row = np.r_[a[use], b[use]]
    col = np.r_[b[use], a[use]]
    shape = (sites, sites)
    contact = csr_matrix((np.ones(len(row)), (row, col)), shape=shape)
    nearby, shuffle = np.zeros(shape), np.zeros(shape)
    rng = np.random.default_rng(44117)
    for i, count in enumerate(np.diff(contact.indptr)):
        if count:
            dist = abs(mapped - i)
            # Stable sorting puts the focal site first and resolves ties by site index.
            nearby[i, mapped[np.argsort(dist, kind='stable')[1:count+1]]] = 1.
            shuffle[i, rng.choice(mapped[dist > 2], size=count, replace=False)] = 1.
    return {'contact': contact, 'sequence': csr_matrix(nearby), 'shuffle': csr_matrix(shuffle)}


def parent_distance(parent, pairs):
    """Total variation between the two marginal ancestral AA distributions."""
    mass = parent.sum(axis=2, keepdims=True)
    parent = np.divide(parent, mass, out=np.zeros_like(parent), where=mass > 0)
    tv = np.empty((len(pairs), parent.shape[1]))
    for start in range(0, len(pairs), 64):
        sl = slice(start, start + 64)
        a, b = pairs[sl].T
        tv[sl] = .5 * np.abs(parent[a] - parent[b]).sum(axis=2)
    valid = (mass[:, :, 0] > 0)
    supported = valid[pairs[:, 0]] & valid[pairs[:, 1]]
    tv[~supported] = 0.
    return tv, supported


def features(parent, pairs, edges):
    tv, valid = parent_distance(parent, pairs)
    common = valid.copy()
    x = {}
    for key, graph in neighborhood_maps(tv.shape[1], edges).items():
        count = (graph @ valid.T).T
        common &= count > 0
        x[key] = np.divide((graph @ tv.T).T, count, out=np.zeros_like(tv), where=count > 0)
    # The global comparator also leaves the focal site out.
    count = valid.sum(axis=1, keepdims=True) - valid
    x['global'] = np.divide(tv.sum(axis=1, keepdims=True) - tv, count, out=np.zeros_like(tv), where=count > 0)
    common &= count > 0
    # All methods see identical pair-site support. A negative sentinel is
    # distinct from zero mismatch (including a common parent).
    for values in x.values():
        values[~common] = -1.
    return x


@dataclass
class Fit:
    beta: np.ndarray
    center: np.ndarray

    def factors(self, x):
        ok = (x[0] >= 0) & (self.center > 0)
        v = np.exp(-sum(b * feature for b, feature in zip(self.beta, x, strict=True)))
        return np.divide(v, self.center, out=np.ones_like(v), where=ok)


def within_pair(y, e, feature):
    """Profile out pair and site intercepts by matching both training margins."""
    left, right = y.sum(axis=1), y.sum(axis=0)
    mass = left.sum()
    observed = np.einsum('ij,ij->', y, feature)
    cap = np.log(100.)

    def score(b):
        mean = np.exp(-b * feature)
        mean *= e
        v = np.ones_like(right)
        for _ in range(500):
            u = np.divide(left, mean @ v, out=np.zeros_like(left), where=left > 0)
            v = np.divide(right, mean.T @ u, out=np.zeros_like(right), where=right > 0)
            if np.abs(u * (mean @ v) - left).sum() <= 1.e-10 * mass:
                mean *= feature
                return (observed - u @ (mean @ v)) / mass
        raise RuntimeError('Pair/site margin balancing did not converge.')

    if score(0.) >= -1.e-10:
        return 0.
    if score(cap) <= 0.:
        return cap
    return brentq(score, 0., cap)


def calibrate(observed, expected, x, *, condition_pairs=False):
    """Fit a nonnegative decay within sites, conditioning on their training totals.

    Each input matrix has training pairs as rows and sites as columns.
    Missing cells and sites without expected training mass retain factor one.
    """
    ok = x[0] >= 0
    e = np.where(ok, expected, 0.)
    total = e.sum(axis=0)
    y = np.where(ok & (total > 0), observed, 0.)
    site_mass = y.sum(axis=0)
    normalizer = site_mass.sum()
    if not normalizer:
        return Fit(np.zeros(len(x)), np.ones_like(total))
    features = [np.where(ok, f, 0.) for f in x]
    observed_stat = np.array([np.einsum('ij,ij->', y, f) for f in features])

    def loss(beta):
        z = -beta[0] * features[0]
        for b, f in zip(beta[1:], features[1:], strict=True):
            z -= b * f
        np.exp(z, out=z)
        z *= e
        den = z.sum(axis=0)
        ratio = np.divide(den, total, out=np.ones_like(den), where=total > 0)
        loss = observed_stat @ beta + site_mass @ np.log(ratio)
        scale = np.divide(site_mass, den, out=np.zeros_like(den), where=den > 0)
        grad = observed_stat - np.array([np.einsum('ij,ij->j', z, f) @ scale for f in features])
        return loss / normalizer, grad / normalizer

    if condition_pairs:
        feature, = features
        beta = np.array([within_pair(y, e, feature)])
    else:
        fit = minimize(loss, np.zeros(len(x)), jac=True, method='L-BFGS-B',
                       bounds=[(0., np.log(100.))] * len(x), options={'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 60})
        if not fit.success:
            raise RuntimeError(str(fit))
        beta = fit.x
    v = np.exp(-sum(b * f for b, f in zip(beta, features, strict=True)))
    center = np.divide(np.einsum('ij,ij->j', e, v), total, out=np.zeros_like(total), where=total > 0)
    return Fit(beta, center)
