"""Check the contact weight against the full, penalized exchange score."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from exchanges import LIMITS, NAMES, PENALTY, comparisons, design
from fit_exchange import BASES, HERE, inputs, load, sample


def records(pairs, group, y, b, x):
    """Build weighted alternatives for G and a second term, keeping only informative rows."""
    if x.shape != (len(pairs), 2) or np.any((b == 0.) & (y > 0.)):
        raise ValueError('Expected two predictors and compatible supports.')
    count, parts = 0, []
    for label in np.unique(group):
        ids = (group == label) & (b > 0.)
        obs = y[ids]
        z = np.column_stack((np.log(b[ids]), x[ids]))
        for i, j, k, m in comparisons(pairs[ids]):
            a, c = obs[i] * obs[j], obs[k] * obs[m]
            keep = (a + c) > 0.
            count += len(a)
            if keep.any():
                features = (z[i] + z[j]) - (z[k] + z[m])
                parts.append(np.column_stack((a[keep], c[keep], features[keep])))
    if not parts:
        return count, 0., None
    block = np.concatenate(parts).T.copy()
    mass = block[:2].sum()
    block[:2] /= mass
    return count, mass, block


def derivatives(block, g, c, *, curvature=False):
    a, b, offset, x, z = block
    logit = offset + g * x
    if c:
        logit += c * z
    left, right = expit(-logit), expit(logit)
    r = a * left - b * right
    u = np.array([r @ x, r @ z])
    if not curvature:
        return u
    w = (a + b) * left * right
    return u, np.array([w @ (x * x), w @ (z * z)])


def panel_gradient(blocks, penalty=PENALTY):
    """Cache results at shared parameter values, before omitting a gene."""
    genes = sorted(gene for gene in blocks if blocks[gene] is not None)
    if not genes:
        raise ValueError('No exchange mass.')

    @lru_cache(maxsize=None)
    def components(g, c):
        return np.stack([derivatives(blocks[k], g, c) for k in genes])

    def gradient(g, c, omit=None):
        rows = components(g, c)
        if omit is not None:
            if omit not in blocks:
                raise ValueError('Unknown omitted gene.')
            rows = rows[[gene != omit for gene in genes]]
        if not len(rows):
            raise ValueError('No remaining training exchange mass.')
        return rows.mean(axis=0) - penalty * (g + c)
    return gradient


def optimum(gradient, omit, limit):
    """Profile out G for fixed C. The derivative along the upper edge subtracts dL/dG."""
    if limit <= 0.:
        raise ValueError('Expected a positive limit.')

    @lru_cache(maxsize=None)
    def profile(c):
        end = limit - c

        def direction(g):
            return gradient(g, c, omit)[0]

        if end == 0. or direction(0.) <= 0.:
            g = 0.
        elif direction(end) >= 0.:
            g = end
        else:
            g = brentq(direction, 0., end, xtol=1.e-13)
        u, v = gradient(g, c, omit)
        change = v - max(0., u) if g == end else v
        return g, change, u, v

    single, initial, dg, dc = profile(0.)
    if initial <= 0.:
        c = 0.
    elif profile(limit)[1] >= 0.:
        c = limit
    else:
        c = brentq(lambda t: profile(t)[1], 0., limit, xtol=1.e-13)
    g, _, u, v = profile(c)
    gap = limit * max(0., u, v) - g * u - c * v
    if not np.isfinite(gap) or abs(gap) > 1.e-11 or min(g, c) < 0. or g + c > limit + 1.e-12:
        raise ArithmeticError('Unverified exchange optimum.')
    return dict(single=single, gradient_G=dg, gradient_C=dc, feasible_C=initial, G=g, C=c, gap=gap)


def prepare(root, baseline, audit, genes, term='C'):
    blocks = {}
    for gene in genes:
        data = inputs(root, 'enzymes', gene)
        b, x = design(data, baseline)
        active = x[:, [0, NAMES.index(term)]]
        n, mass, block = records(data['pairs'], data['group'], data['OCNany2spe'], b, active)
        old = audit.loc[gene]
        if n != old.supported:
            raise ValueError('Changed number of comparisons.')
        np.testing.assert_allclose(mass, old.mass, rtol=1.e-12)
        if block is not None:
            u, h = derivatives(block, 0., 0., curvature=True)
            np.testing.assert_allclose(u, [old.gradient_G, old['gradient_' + term]], rtol=1.e-11, atol=1.e-14)
            np.testing.assert_allclose(h, [old.curvature_G, old['curvature_' + term]], rtol=1.e-11, atol=1.e-14)
        blocks[gene] = block
    print(baseline, 'checked', sum(v.shape[1] for v in blocks.values() if v is not None),
          'positive comparisons', flush=True)
    return blocks


def train(root, baseline, audit, genes):
    blocks = prepare(root, baseline, audit, genes)
    gradient = panel_gradient(blocks)
    for omit in [None, *genes]:
        reference = load(omit)[baseline]
        for limit in LIMITS:
            earlier = reference[f'{int(limit)}_GC']
            result = optimum(gradient, omit, limit)
            yield dict(baseline=baseline, omitted=omit or 'none', limit=limit,
                       quadratic_G=earlier[0], quadratic_C=earlier[1], **result)
        print(baseline, omit, 'verified', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit = pd.read_table(HERE / 'exchange_training.tsv')
    genes, _ = sample('enzymes')
    results = []
    for label in BASES:
        frame = audit[audit.baseline == label].set_index('dataset')
        if sorted(frame.index) != genes:
            raise ValueError('Missing or duplicated enzyme.')
        results.extend(train(args.root, label, frame, genes))
    pd.DataFrame(results).to_csv(args.out, mode='x', sep='\t', index=False, float_format='%.17g')


if __name__ == '__main__':
    main()
