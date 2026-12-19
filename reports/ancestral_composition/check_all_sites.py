"""Independently check structure-free eligibility, conditional losses and fold predictions."""
import numpy as np

from all_sites import NAMES, divergence, reduce_training, structural, unmasked_fold
from fit_all_sites import DIRECTIONS, OBJECTIVES, Sample, coefficients
from learn import PENALTY
from predict_all_sites import predict


def check_fit(records, packs, method):
    n = len(NAMES)
    prefix = 'direct_codon_' if method == 'pair' else ''
    pooled = [{key: v[prefix + key] for key in ['x', 'y', 'codon']} for v in packs]
    for item in pooled:
        item['x'] = item['x'][:, :, :n]
    sample = Sample.pool(pooled, 'codon', n)
    genes = list('ABC')
    fitted = list(coefficients(sample, genes, method, 'codon'))
    for row in fitted:
        beta = np.array([row[key] for key in NAMES])
        gain = []
        for gene, (y, b, folds) in zip(genes, records, strict=True):
            if row['heldout'] == gene:
                continue
            value = 0.
            for f in folds:
                a, observed = b[f.ids], y[f.ids]
                effect = np.stack([np.where(mask, f.x[:, :n] @ beta, 0.) for mask in f.active])
                if method == 'pair':
                    effect = (a * effect).sum(axis=1) / a.sum(axis=1)
                    a, observed = a.sum(axis=1), observed.sum(axis=1)
                log_scale = np.log(np.sum(a * np.exp(effect)) / a.sum())
                value += np.sum(observed * (effect - log_scale))
            gain.append(value / y.sum())
        direct = np.mean(gain) - .5 * PENALTY * beta @ beta
        np.testing.assert_allclose(direct, row['training_gain'], rtol=0., atol=1.e-12)


def check():
    rng = np.random.default_rng(27693)
    records, packs = [], []
    for i in range(15):
        length = 33 + i
        tv = rng.random((22, length))
        valid = rng.random(tv.shape) > .25
        valid[:, 0] = False
        valid[0] = False
        valid[0, 5] = True
        tv[~valid] = np.nan
        g = divergence(tv, valid)
        for k, (d, observed) in enumerate(zip(tv, valid, strict=True)):
            for site in range(length):
                keep = observed & (np.arange(length) != site)
                value = d[keep].mean() if observed[site] and keep.any() else -1.
                np.testing.assert_allclose(g[k, site], value, rtol=0., atol=1.e-14)
        tv[~valid] = 0.
        xyz = rng.normal(size=(length, 3))
        xyz[rng.random(length) < .25] = np.nan
        if not i:
            xyz[:] = np.nan
        variants = [None, structural(xyz), structural(rng.permutation(xyz))]
        sets = np.arange(len(tv)) % 3
        y, b = rng.exponential(size=(2, *tv.shape))
        beta = {}
        for method in OBJECTIVES:
            for name in DIRECTIONS:
                vector = rng.normal(size=len(NAMES))
                vector[[k not in name for k in NAMES]] = 0.
                beta[method + '_' + name] = vector
        for j, mapping in enumerate(variants):
            folds = [unmasked_fold(tv, valid, sets != k, sets == k, mapping) for k in range(3)]
            for k, f in enumerate(folds):
                scrambled = tv.copy()
                scrambled[sets == k] = rng.random(tv[sets == k].shape)
                repeat = unmasked_fold(scrambled, valid, sets != k, sets == k, mapping)
                np.testing.assert_array_equal(f.x, repeat.x)
                np.testing.assert_array_equal(f.active, valid[f.ids] & valid[sets != k].any(axis=0))
                if mapping is not None:
                    np.testing.assert_array_equal(f.x[~mapping[0], 2:4], 0.)
            fitted = predict(y, b, folds, beta)
            if j == 0:
                reference = fitted
            else:
                for item, original in zip(fitted, reference, strict=True):
                    for method in OBJECTIVES:
                        np.testing.assert_array_equal(item[method + '_VA'], original[method + '_VA'])
            for name, row in fitted[0].items():
                for f in folds:
                    np.testing.assert_allclose(row[f.ids].sum(), b[f.ids].sum(), rtol=1.e-12)
            if j == 1 and i < 3:
                records.append((y, b, folds))
                packs.append(reduce_training(y, dict(codon=b, empirical_all=b), folds))
    for method in OBJECTIVES:
        check_fit(records, packs, method)
    print('Verified all-position means, coordinate invariance, focal exclusion and 24 likelihoods.')


if __name__ == '__main__':
    check()
