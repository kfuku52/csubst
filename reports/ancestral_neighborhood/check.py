"""Numerical checks and a distance-only signal evaluated on real pair/site templates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import calibrate, features, neighborhood_maps, parent_distance
from run import HERE


def checks():
    parent = np.array([[[1., 0.], [.2, .8], [.3, .7], [.1, .9], [0., 0.]],
                       [[1., 0.], [.5, .5], [.3, .7], [.9, .1], [1., 0.]]])
    pairs = np.array([[0, 1], [1, 0], [0, 0]])
    d, ok = parent_distance(parent, pairs)
    np.testing.assert_allclose(d[0], [0., .3, 0., .8, 0.])
    assert not ok[0, 4]
    np.testing.assert_array_equal(d[0], d[1])
    np.testing.assert_array_equal(d[2], 0.)
    edges = pd.DataFrame({'site_a': [1, 1, 1, 2], 'site_b': [2, 4, 5, 5], 'angstrom': [4., 7., 6., 5.]})
    graph = neighborhood_maps(5, edges)
    for m in graph.values():
        np.testing.assert_array_equal(m.diagonal(), 0.)
        np.testing.assert_array_equal(m.sum(axis=1).A1, [2, 1, 0, 1, 2])
    x = features(parent, pairs, edges)['contact']
    np.testing.assert_allclose(x[0, 0], .8)
    np.testing.assert_array_equal(x[0], x[1])
    assert x[0, 4] == -1 and x[0, 2] == -1
    rng = np.random.default_rng(873)
    x = rng.random((35, 50))
    e = rng.uniform(.01, 2., x.shape)
    site = rng.uniform(.1, 2., x.shape[1])
    pair = rng.uniform(.1, 2., (len(x), 1))
    y = e * np.exp(-1.3 * x) * site
    for within in [False, True]:
        fit = calibrate(y * pair if within else y, e, [x], condition_pairs=within)
        np.testing.assert_allclose(fit.beta, [1.3], atol=1.e-6)
        np.testing.assert_allclose((e * fit.factors([x])).sum(axis=0), e.sum(axis=0), rtol=1.e-12)
        null = calibrate(e, e, [x], condition_pairs=within)
        np.testing.assert_allclose(null.factors([x]), 1., atol=1.e-10)
        np.testing.assert_array_equal(fit.factors([np.full_like(x, -1.)]), 1.)
    np.testing.assert_array_equal(calibrate(e * pair * site, e, [x], condition_pairs=True).beta, 0.)
    x[:, 2] = -1.
    assert (calibrate(y, e, [x]).factors([np.abs(x)])[:, 2] == 1.).all()


def stress(root):
    """Exact expected counts, no contact effect. Only a genuine distance gradient."""
    cb = pd.read_table(root / 'pairs.tsv')
    pairs = cb[['branch_id_1', 'branch_id_2']].to_numpy()
    groups = cb[['fold_a', 'fold_b']].to_numpy()
    edges = pd.read_table(HERE / (root.name + '.contacts.tsv'))
    x = features(np.load(root / 'parents.npy'), pairs, edges)['contact']
    signal = np.exp(-.5 * cb.dist_bl.to_numpy())
    estimates = np.zeros((3, len(cb)))
    for i, j in np.unique(groups, axis=0):
        train = ~np.isin(groups, [i, j]).any(axis=1)
        test = (groups == [i, j]).all(axis=1)
        select = train[train | test]
        counts = np.load(root / f'{i}-{j}-N.npy')
        e, target = counts[select], counts[~select]
        estimates[0, test] = target.sum(axis=1)
        for row, within in enumerate([False, True], 1):
            fit = calibrate(e * signal[train, None], e, [x[train]], condition_pairs=within)
            estimates[row, test] = (target * fit.factors([x[test]])).sum(axis=1)
    np.testing.assert_allclose(estimates[0], estimates[2], rtol=1e-9, atol=0.)
    band = pd.qcut(cb.dist_bl, 4, labels=False)
    observed = estimates[0] * signal
    def contrast(expected):
        w = np.bincount(band, weights=observed) / np.bincount(band, weights=expected)
        return w[0] / w[-1]
    return dict(dataset=root.name, truth=contrast(estimates[0]), contact=contrast(estimates[1]),
                within_contact=contrast(estimates[2]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work
    checks()
    results = pd.DataFrame([stress(work / name) for name in ['PEPC', 'PGK']])
    results.to_csv(work / 'stress.tsv', sep='\t', index=False, float_format='%.10g')
    print(results.to_string(index=False))
