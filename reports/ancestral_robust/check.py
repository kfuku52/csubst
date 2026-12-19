"""Compare the moment reduction and deletion envelopes with explicit refits."""
from contextlib import chdir
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from influence import MODES, moments
from run import features, inputs
from linear import diagnostic
from measure import correct  # noqa: E402
from projections import choose, overlap  # noqa: E402


def direct(ids, y, e, x, bands, exhaustive=True):
    curve = moments(ids, y, e, x, bands)
    observed = np.where((x >= 0) & (np.where(x >= 0, e, 0.).sum(axis=0) > 0), y, 0.)
    site = observed.sum(axis=0).argmax()
    labels = np.unique(ids)
    involved = np.array([(ids == b).any(axis=1) for b in labels])
    branch = (involved @ observed.sum(axis=1)).argmax()
    assert curve.site == site and curve.labels[curve.branch] == labels[branch]

    def pilot(site_out=None, branch_out=None):
        m = observed.copy()
        active = np.ones(len(labels), dtype=bool)
        if site_out is not None:
            m[:, site_out] = 0.
        if branch_out is not None:
            m[involved[branch_out]] = 0.
            active[branch_out] = False
        total = involved @ m.sum(axis=1)
        w = np.ones(len(ids))
        for h, rows in zip(total, involved, strict=True):
            if h > 0.:
                w[rows] = np.minimum(w[rows], 2*total[active].mean()/h)
        return w

    weights = pilot()
    steps = {v['mode']: v for v in diagnostic(ids, y, e, x, bands)} if observed.sum() > 0 else {}
    for mode in MODES:
        ans = curve.fit(mode)

        def estimate(drop_s=None, drop_b=None, refresh=False, linear=False):
            r = np.ones(len(ids))
            if mode in ('branch', 'combined'):
                r = pilot(drop_s, drop_b) if refresh else weights.copy()
            if drop_b is not None:
                r[involved[drop_b]] = 0.
            z = observed * r[:, None]
            if drop_s is not None:
                z[:, drop_s] = 0.
            counts = z.sum(axis=0)
            if mode in ('root', 'combined', 'cap'):
                large = counts > 1.
                target = np.ones_like(counts) if mode == 'cap' else counts**(1./ids.shape[1])
                z[:, large] *= target[large]/counts[large]
            if linear:
                p = np.where(x >= 0., e*r[:, None], 0.)
                total = p.sum(axis=0)
                p /= np.where(total > 0., total, 1.)
                delta = (p*x).sum(axis=0)-x
                return (z*delta).sum() / (z.sum(axis=0)*(p*delta**2).sum(axis=0)).sum()
            return correct(z, e*r[:, None], x)[0]

        expected = [estimate(), estimate(drop_s=site, refresh=True), estimate(drop_b=branch, refresh=True)]
        result = [ans['beta'], ans['top_site_beta'], ans['top_branch_beta']]
        if exhaustive:
            sites = [estimate(drop_s=j) for j in range(y.shape[1])]
            branches = [estimate(drop_b=i) for i in range(len(labels))]
            expected += [min(sites), max(sites), min(branches), max(branches)]
            result += [ans[k] for k in ('site_lo', 'site_hi', 'branch_lo', 'branch_hi')]
            if steps:
                value = estimate(linear=True)
                expected += [value, max(abs(value-estimate(drop_s=j, linear=True)) for j in range(y.shape[1])),
                             max(abs(value-estimate(drop_b=i, linear=True)) for i in range(len(labels)))]
                result += [steps[mode][key] for key in ('step', 'step_site', 'step_branch')]
        np.testing.assert_allclose(result, expected, rtol=1.e-8, atol=1.e-8, err_msg=mode)
    for slope in [0., .7, 2.1, np.log(100.)]:
        prediction = correct(y, e, x, slope)[1]
        np.testing.assert_allclose(curve.expect(slope), np.bincount(bands, weights=prediction, minlength=4),
                                   rtol=1.e-10, atol=1.e-13)


def synthetic():
    rng = np.random.default_rng(419)
    for k in (2, 3):
        ids = np.array(list(combinations([0, 2, 3, 8, 9, 11, 15, 16], k)))
        for slope in (-2., 1.1, 8.):
            x, e = rng.random((2, len(ids), 13))
            y = e*np.exp(-slope*x) * rng.uniform(.2, 2., size=e.shape)
            y[ids[:, 0] == 0, 3] *= 15
            e[:, -1] = 0.
            x[::7, ::3] = -1.
            x[:, -2] = -1.
            direct(ids, y, e, x, np.arange(len(ids)) % 4)
    direct(ids, np.zeros_like(y), e, x, np.arange(len(ids)) % 4)
    print('All synthetic deletion and prediction checks passed.', flush=True)


if __name__ == '__main__':
    synthetic()
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]).resolve()
        with TemporaryDirectory() as temp, chdir(temp):
            graph, observed, models = inputs(root)
            for k in (2, 3):
                ids = choose(graph[0], k, 0, 31)
                ids = ids[np.random.default_rng(417).choice(len(ids), size=384, replace=False)]
                x, bands = features(graph, ids)
                for name, p in models.items():
                    direct(ids, overlap(observed, ids), overlap(p, ids), x, bands, exhaustive=False)
                    print('Real refits verified', root.name, name, k, flush=True)
