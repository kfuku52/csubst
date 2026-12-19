"""Sensitivity of an unbounded linearization at the unadjusted model."""
from contextlib import chdir
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from influence import MODES, rows, site_weights
from run import choose, features, inputs, overlap


def step(block, mode, k):
    y, yx, e, ex, ex2 = block
    w = site_weights(y, mode, k)
    mu = np.divide(ex, e, out=np.zeros_like(e), where=e > 0)
    var = np.divide(ex2, e, out=np.zeros_like(e), where=e > 0) - mu**2
    valid = (e > 0) & (y > 0)
    num = np.where(valid, w*(mu*y-yx), 0.)
    den = np.where(valid, w*y*np.maximum(var, 0.), 0.)
    return num, den


def diagnostic(ids, y, e, x, bands):
    ok = x >= 0
    obs = np.where(ok & (np.where(ok, e, 0.).sum(axis=0) > 0.), y, 0.)
    labels, forms, _, _ = rows(ids, obs, bands)
    h = len(labels)+1
    # At beta=0 only three moments of E are needed.
    forms = forms[:2*h].tocsc()
    out = np.zeros((5, 2*h, x.shape[1]))
    for first in range(0, len(ids), 2048):
        sl = slice(first, first+2048)
        a = forms[:, sl].tocsr()
        out[0] += a @ obs[sl]
        out[1] += a @ (obs[sl]*x[sl])
        v = np.where(ok[sl], e[sl], 0.)
        for power in range(3):
            if power:
                v *= x[sl]
            out[2+power] += a @ v
    for mode in MODES:
        i = h if mode in ('branch', 'combined') else 0
        n, d = step(out[:, i], mode, ids.shape[1])
        nb, db = step(out[:, i:i+1]-out[:, i+1:i+h], mode, ids.shape[1])
        if d.sum() <= d.max() or (db.sum(axis=1) <= 0.).any():
            raise ValueError('Degenerate leave-one information.')
        value = n.sum()/d.sum()
        site = (n.sum()-n)/(d.sum()-d)
        branch = nb.sum(axis=1)/db.sum(axis=1)
        yield dict(mode=mode, step=value, step_site=np.abs(site-value).max(),
                   step_branch=np.abs(branch-value).max())


if __name__ == '__main__':
    root, output = (Path(a).resolve() for a in sys.argv[1:])
    with TemporaryDirectory() as tmp, chdir(tmp):
        graph, observed, predictions = inputs(root)
        records = []
        for k in (2, 3):
            ids = choose(graph[0], k, 0, 0)
            x, bands = features(graph, ids)
            y = overlap(observed, ids)
            for method, p in predictions.items():
                for data in diagnostic(ids, y, overlap(p, ids), x, bands):
                    records.append(dict(gene=root.name, k=k, method=method, **data))
            del x, y
        pd.DataFrame(records).to_csv(output, sep='\t', index=False, mode='x', float_format='%.12g')
