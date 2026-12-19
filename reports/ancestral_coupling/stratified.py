"""Estimate a common near/far log contrast allowing a separate intercept per clade holdout."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from empirical import REGULAR, TERMINAL
from apply_model import METHODS

HERE = Path(__file__).resolve().parent


def fitted_near(p, r, log_odds):
    """Near N share of the total across both bands, holding both row and column sums fixed.

    p is the share in the near band and r is the share of N among N and S.
    The two-by-two table with the prescribed odds ratio has a unique feasible root.
    """
    w = expit(log_odds)
    a = 1. - 2. * w
    b = (1. - w) * (1. - p - r) + w * (p + r)
    c = w * p * r
    root = np.sqrt(np.maximum(b * b + 4. * a * c, 0.))
    x = np.zeros_like(p)
    positive = b >= 0.
    # Choose equivalent quadratic formulas to avoid subtractive cancellation.
    np.divide(2. * c, b + root, out=x, where=positive & (b + root > 0.))
    np.divide(root - b, 2. * a, out=x, where=~positive)
    return np.clip(x, np.maximum(0., p + r - 1.), np.minimum(p, r))


def profile(n, s, en, es):
    """Solve the profile score with near and far in columns zero and one."""
    total = n + s
    mask = (total > 0.).all(axis=1) & (n.sum(axis=1) > 0) & (s.sum(axis=1) > 0)
    mask &= (en > 0.).all(axis=1) & (es > 0.).all(axis=1)
    if not mask.any():
        return np.nan, mask
    count = total[mask].sum(axis=1)
    p = total[mask, 0] / count
    r = n[mask].sum(axis=1) / count
    offset = np.log(en[mask]) - np.log(es[mask])
    observed = n[mask, 0].sum()

    def score(beta):
        return count @ fitted_near(p, r, offset[:, 0] - offset[:, 1] + beta) - observed

    if score(-80.) >= 0. or score(80.) <= 0.:
        return np.nan, mask
    return brentq(score, -80., 80.), mask


def contrast(frame, base, method):
    """Aggregate four counts by distance and the two held-out clades before profiling."""
    band = np.searchsorted(frame.dist_bl.quantile([.25, .5, .75]).to_numpy(), frame.dist_bl)
    selected = (band == 0) | (band == 3)
    _, groups = np.unique(frame[['fold_a', 'fold_b']].to_numpy(), axis=0, return_inverse=True)
    cells = 2 * groups + (band == 3)
    size = 2 * (groups.max() + 1)

    def aggregate(col):
        return np.bincount(cells[selected], weights=frame[col].to_numpy()[selected], minlength=size).reshape(-1, 2)

    n, s = aggregate('OCNany2spe'), aggregate('OCSany2spe')
    en = aggregate(base if method == 'none' else f'{base}:{method}')
    es = aggregate('codon_ECS' if base == 'codon' else 'ECSany2spe')
    beta, mask = profile(n, s, en, es)
    return dict(baseline=base, model=method, log_ratio=beta, folds=mask.sum(), total=len(mask),
                matches=n[mask].sum(), all_matches=n.sum(), pairs=(mask[groups] & selected).sum(),
                all_pairs=selected.sum())


def rows(gene, root):
    frame = pd.read_table(root / gene / 'regular.tsv.gz')
    strict = pd.read_table(root / gene / 'strict.tsv.gz')
    for subset, data, bases in [('all', frame, REGULAR), ('terminal', frame[frame.terminal], REGULAR),
                                ('strict', strict, TERMINAL)]:
        for base in bases:
            raw = contrast(data, base, 'none')
            yield dict(gene=gene, subset=subset, **raw)
            for method in METHODS:
                result = contrast(data, base, method)
                if method == 'intercept' and (data[base + ':intercept'] > 0.).all():
                    np.testing.assert_allclose(result['log_ratio'], raw['log_ratio'], rtol=1.e-9, atol=1.e-10)
                    assert raw['pairs'] == result['pairs']
                yield dict(gene=gene, subset=subset, **result)


def check():
    rng = np.random.default_rng(1801)
    for _ in range(64):
        en, es, s = rng.uniform(.1, 100., (3, 15, 2))
        target = rng.uniform(-2., 2.)
        scale = rng.lognormal(size=(15, 1))
        n = s * en / es * scale * [np.exp(target), 1.]
        estimated, mask = profile(n, s, en, es)
        assert mask.all()
        np.testing.assert_allclose(estimated, target, atol=1.e-11)
        alt, _ = profile(n, s, en * rng.lognormal(size=(15, 1)), es)
        np.testing.assert_allclose(alt, estimated, atol=1.e-11)
        reverse, _ = profile(*[v[:, ::-1] for v in (n, s, en, es)])
        np.testing.assert_allclose(reverse, -estimated, atol=1.e-11)
    empty = np.zeros_like(s)
    assert np.isnan(profile(n, s, empty, es)[0])
    np.testing.assert_allclose(fitted_near(np.array([.4, .8]), np.array([.7, .3]), np.zeros(2)), [.28, .24])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    check()
    table = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv')
    genes = ['PEPC', 'PGK'] if args.controls else table[table.status == 'included'].gene.to_list()
    results = pd.DataFrame([row for gene in genes for row in rows(gene, args.root)])
    results.to_csv(args.output, sep='\t', index=False, na_rep='NA', float_format='%.10g', mode='x')
    if args.controls:
        print(results[(results.subset == 'all') & (results.baseline == 'N_moment')].round(4).to_string(index=False))
