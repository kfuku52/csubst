"""Site and branch influence for the conditional, one-parameter ECN adjustment."""
from math import exp, factorial

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, vstack

CAP = np.log(100.)
MID = CAP / 2
MODES = ('ordinary', 'root', 'cap', 'branch', 'combined')


def site_weights(mass, mode, k):
    if mode == 'cap':
        return 1. / np.maximum(1., mass)
    if mode in ('root', 'combined'):
        return np.maximum(1., mass)**(1./k - 1.)
    return np.ones_like(mass)


def incidence(ids):
    labels, index = np.unique(ids, return_inverse=True)
    m, k = ids.shape
    matrix = csr_matrix((np.ones(m*k), (index.ravel(), np.repeat(np.arange(m), k))),
                        shape=(len(labels), m))
    return labels, index.reshape(ids.shape), matrix


def branch_weights(totals, index, removed=None):
    threshold = 2 * totals.sum() / (len(totals) - int(removed is not None))
    peak = totals[index].max(axis=1)
    w = np.minimum(1., np.divide(threshold, peak, out=np.ones_like(peak), where=peak > 0))
    if removed is not None:
        w[(index == removed).any(axis=1)] = 0.
    return w


def rows(ids, y, bands):
    labels, index, mat = incidence(ids)
    totals = mat @ y.sum(axis=1)
    site = y.sum(axis=0).argmax()
    branch = totals.argmax()
    w = branch_weights(totals, index)
    removed_site = branch_weights(mat @ (y.sum(axis=1)-y[:, site]), index)
    removed_branch = branch_weights(mat @ np.where((index == branch).any(axis=1), 0., y.sum(axis=1)),
                                    index, branch)
    # Each block contains the total and the contribution involving each branch.
    basic = vstack([csr_matrix(np.ones((1, len(ids)))), mat], format='csr')
    groups = csr_matrix((np.ones(len(ids)), (bands, np.arange(len(ids)))), shape=(4, len(ids)))
    matrix = vstack([basic, basic.multiply(w), csr_matrix(removed_site[None, :]),
                     csr_matrix(removed_branch[None, :]), groups], format='csr')
    return labels, matrix, site, branch


def moments(ids, y, e, x, bands):
    """Accumulate moments near the middle of the bounded slope interval.

    The first two rows per group contain observed mass and first moment.
    The remaining rows give the tilted expectation and its successive moments.
    Chunking keeps the combination-by-site scratch arrays bounded.
    """
    valid = x >= 0.
    obs = np.where(valid & (np.where(valid, e, 0.).sum(axis=0) > 0.), y, 0.)
    labels, forms, site, branch = rows(ids, obs, bands)
    forms = forms.tocsc()
    center = x.max() / 2
    radius = MID * max(0., center)
    degree = 2
    while exp(2*radius)*radius**(degree+1)/factorial(degree+1) > 1.e-13:
        degree += 1
    out = np.zeros((degree+4, forms.shape[0], x.shape[1]))
    fixed = np.zeros(4)
    block = max(1, 400_000 // x.shape[1])
    for start in range(0, len(ids), block):
        sl = slice(start, start + block)
        apply = forms[:, sl].tocsr()
        ok = valid[sl]
        u = np.where(ok, x[sl] - center, 0.)
        fixed += apply[-4:] @ np.where(ok, 0., e[sl]).sum(axis=1)
        out[0] += apply @ obs[sl]
        out[1] += apply @ (obs[sl]*u)
        v = np.exp(-MID * u) * np.where(ok, e[sl], 0.)
        for j in range(degree+2):
            if j:
                v *= u
            out[j+2] += apply @ v
    return Curve(out, labels, site, branch, fixed, ids.shape[1])


def tilted(a, beta):
    z = MID - beta
    result = a[-1].copy()
    for j in range(len(a)-1, 0, -1):
        result *= z/j
        result += a[j-1]
    return result


def solve(score):
    if score(0.) >= 0.:
        return 0.
    if score(CAP) <= 0.:
        return CAP
    return brentq(score, 0., CAP, xtol=1.e-10)


def score_function(block, mode, k):
    y, yx = block[:2]
    weight = site_weights(y, mode, k)

    def score(beta):
        den = tilted(block[2:-1], beta)
        num = tilted(block[3:], beta)
        mu = np.divide(num, den, out=np.zeros_like(den), where=den > 0)
        return np.where((den > 0) & (y > 0), weight * (yx - y*mu), 0.)
    return score


def extrema(scores):
    # All deletion scores are nondecreasing. Their maximum and minimum
    # cross zero at the smallest and largest of the individual roots.
    return solve(lambda b: scores(b).max()), solve(lambda b: scores(b).min())


class Curve:
    def __init__(self, values, labels, site, branch, fixed, k):
        self.a = values
        self.labels = labels
        self.site = site
        self.branch = branch
        self.fixed = fixed
        self.k = k
        self.mass = tilted(values[2:-1, -4:], 0.).sum(axis=0)
        self.base = self.expect(0.)

    def expect(self, beta):
        # Predictions always use the full unweighted baseline on the original bands.
        v = tilted(self.a[2:-1, -4:], beta)
        den = v.sum(axis=0)
        scale = np.divide(self.mass, den, out=np.ones_like(den), where=den > 0)
        result = v @ scale + self.fixed
        np.testing.assert_allclose(result.sum(), self.mass.sum()+self.fixed.sum(), rtol=1.e-11, atol=1.e-90)
        return result

    def contrast(self, raw, beta):
        relative = self.expect(beta) / self.base
        return raw - np.log(relative[0]) + np.log(relative[-1])

    def fit(self, mode):
        robust = mode in ('branch', 'combined')
        start = (len(self.labels)+1) if robust else 0
        full = self.a[:, start]
        by_branch = self.a[:, start+1:start+1+len(self.labels)]
        without = full[:, None, :] - by_branch
        score = score_function(full, mode, self.k)
        beta = solve(lambda b: score(b).sum())

        def omit_site(b):
            v = score(b)
            return v.sum() - v

        lo_s, hi_s = extrema(omit_site)
        bscore = score_function(without, mode, self.k)
        lo_b, hi_b = extrema(lambda b: bscore(b).sum(axis=1))
        top_s = self.a[:, -6] if robust else full
        top_b = self.a[:, -5] if robust else without[:, self.branch]
        no_site = score_function(np.delete(top_s, self.site, axis=1), mode, self.k)
        no_branch = score_function(top_b, mode, self.k)
        mass = full[0] * site_weights(full[0], mode, self.k)
        branch_mass = by_branch[0] @ site_weights(full[0], mode, self.k)
        total = mass.sum()
        return dict(beta=beta, site_lo=lo_s, site_hi=hi_s, branch_lo=lo_b, branch_hi=hi_b,
                    top_site_beta=solve(lambda b: no_site(b).sum()),
                    top_branch_beta=solve(lambda b: no_branch(b).sum()),
                    site_share=mass.max()/total if total else np.nan,
                    branch_share=branch_mass.max()/total if total else np.nan,
                    effective_sites=total**2/(mass @ mass) if total else np.nan)
