"""Generate one or more independent simulation blocks. Never select on the estimated statistic."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from model import FOCAL, Tree
from influence import branch_weights, incidence, site_weights
from measure import correct
from projections import overlap

CAL = 1999
TEST = 1200
SEED = 780361


def adjusted(y, e, x, ids, ordinary=None, combined=None):
    """Full-population normalization, including after the weighted training fit."""
    b, base = correct(y, e, x, fixed=ordinary)
    if combined is None:
        _, index, matrix = incidence(ids)
        h = matrix @ y.sum(axis=1)
        weights = branch_weights(h, index)
        z = y*weights[:, None]
        z *= site_weights(z.sum(axis=0), 'combined', ids.shape[1])
        combined = correct(z, e*weights[:, None], x)[0]
    c, robust = correct(y, e, x, fixed=combined)
    return (b, c), (base, robust)


def score(tree, states, keys, sites, reference=None):
    values, features = tree.infer(states)
    actual = values.pop('observed')
    fitted = {}
    rows = []
    for k, ids in tree.ids.items():
        x = features[k]
        y = overlap(actual['N'], ids)
        observed = {}
        for key in keys:
            mask = tree.focal[key, k]
            true_n, true_s = tree.truth(states, key, k)
            observed[key] = dict(focus=key, k=k, true_n=true_n, true_s=true_s, nsite=len(sites),
                                 on=y[mask].sum(), os=overlap(actual['S'], ids[mask]).sum())
        for method, profile in values.items():
            e = overlap(profile['N'], ids)
            assert (e.sum(axis=0) > 0.).all() and (x >= 0.).all()
            slopes, (ordinary, combined) = adjusted(y, e, x, ids)
            fitted[k, method] = slopes
            if k == 3:
                _, (pair, pair_combined) = adjusted(y, e, x, ids, *fitted[2, method])
            frozen = (ordinary, combined) if reference is None else adjusted(y, e, x, ids, *reference[k, method])[1]
            for key in keys:
                mask = tree.focal[key, k]
                en, es = e[mask].sum(), overlap(profile['S'], ids[mask]).sum()
                row = dict(**observed[key], method=method, en=en, es=es, beta=slopes[0], robust_beta=slopes[1],
                           ordinary=ordinary[mask].sum(), combined=combined[mask].sum(),
                           fixed=frozen[0][mask].sum(), fixed_combined=frozen[1][mask].sum(),
                           pair=pair[mask].sum() if k == 3 else ordinary[mask].sum(),
                           pair_combined=pair_combined[mask].sum() if k == 3 else combined[mask].sum())
                if not all(row[v] > 0 for v in ['on', 'os', 'en', 'es', 'ordinary', 'combined']):
                    raise ValueError('Nonpositive count, check raw statistic.')
                rows.append(row)
    return rows, fitted


def block(tree, i):
    rng, near, far = np.random.SeedSequence([SEED, i]).spawn(3)
    states, classes = tree.simulate(rng)
    null, ref = score(tree, states, FOCAL, [])
    records = [dict(index=i, scenario='null', **r) for r in null]
    if i >= CAL:
        for key, seed in zip(FOCAL, [near, far], strict=True):
            for scenario, alt, sites in tree.alternatives(states, classes, key, seed):
                rows, _ = score(tree, alt, [key], sites, ref)
                records.extend(dict(index=i, scenario=scenario, **r) for r in rows)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('start', type=int)
    parser.add_argument('stop', type=int)
    args = parser.parse_args()
    model = Tree()
    started = monotonic()
    records = []
    for i in range(args.start, args.stop):
        records.extend(block(model, i))
    pd.DataFrame(records).to_csv(args.output, sep='\t', index=False, mode='x', float_format='%.16g')
    print(args.start, args.stop, len(records), 'elapsed', round(monotonic()-started, 3))
