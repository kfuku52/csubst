"""Verify the paired spatial contrast and joint transfer of a true slope and width."""
import numpy as np
import pandas as pd

from evaluate_smooth import choices, evaluate, frequencies, matrix, params
from smooth import BASES, WIDTHS, contrasts, curves

rng = np.random.default_rng(8319)
shape = 31, 45
coords = rng.normal(0., 6., (shape[1], 3))
coords[[4, 25]] = np.nan
valid = rng.random(shape) > .08
tv = rng.random(shape)
results, marginal = contrasts(tv, valid, coords)
reverse, rev_offsets = contrasts(tv[:, ::-1], valid[:, ::-1], coords[::-1])
np.testing.assert_array_equal(marginal, rev_offsets[::-1])
constant, _ = contrasts(np.ones(shape), valid, coords)
for key, z in results.items():
    assert np.isfinite(z).all() and (np.abs(z) <= 1.).all()
    assert not np.any(z[~valid]) and not np.any(z[:, [4, 25]])
    np.testing.assert_array_equal(constant[key], np.zeros_like(z))
    if not key.startswith('swap_'):
        np.testing.assert_allclose(reverse[key][:, ::-1], z, atol=1.e-15)

# Scalar computation checks the offsets, center, both missing masks and units.
for i in range(shape[1]):
    for row in range(4):
        for width in WIDTHS:
            numerator, denom = 0., 1.
            for lag in range(3, min(i + 1, shape[1] - i)):
                sites = [i, i - lag, i + lag]
                if not np.isfinite(coords[sites]).all() or not valid[row, sites].all():
                    continue
                d = np.linalg.norm(coords[sites[1:]] - coords[i], axis=1)
                left, right = np.exp(-.5 * (d / width)**2)
                numerator += (left - right) * (tv[row, i + lag] - tv[row, i - lag])
                denom += left + right
            np.testing.assert_allclose(results['gauss_' + str(width)][row, i], numerator / denom, atol=1.e-15)

# A single eligible offset, with only the left neighbor inside the hard cutoff.
xyz = np.zeros((7, 3))
xyz[0, 0], xyz[-1, 0] = 8., 9.
distance = np.zeros((1, 7))
distance[0, -1] = .8
toy, offsets = contrasts(distance, np.ones_like(distance, dtype=bool), xyz)
np.testing.assert_array_equal(offsets, [0, 0, 0, 1, 0, 0, 0])
np.testing.assert_allclose(toy['hard_8'][0, 3], .4)
flipped, _ = contrasts(distance[:, ::-1], np.ones_like(distance, dtype=bool), xyz)
np.testing.assert_allclose(flipped['hard_8'][0, 3], -.4)

# The generating kernel is one of the candidates. Each pair has a separate nuisance multiplier.
base = rng.uniform(.1, 1., size=shape)
y = base * np.exp(.5 * results['gauss_8']) * rng.uniform(.2, 2., size=(shape[0], 1))
cb = pd.DataFrame(dict(OCNany2spe=y.sum(axis=1), OCSany2spe=3., ECSany2spe=2., codon_ECS=2.,
                       terminal=np.arange(shape[0]) % 2 == 0, dist_bl=rng.random(shape[0])))
one = pd.DataFrame(curves(cb, y, {label: base for label in BASES}, results))
genes = ['A', 'B', 'C']
data = pd.concat([one.assign(dataset=name) for name in genes], ignore_index=True)
draws = frequencies(len(genes), rng, 100)
tables = evaluate(data, genes, draws)
selected = tables['selected']
real = selected[selected.method == 'gauss']
assert (real.gamma == .5).all() and (real.kernel == 'gauss_8').all()
stats = tables['contrasts']
preferred = stats[(stats.candidate == 'gauss') & (stats.metric == 'allocation_gain')]
assert (preferred['mean'] > 0.).all()
assert len(preferred) == 12
train = data[(data.subset == 'all') & (data.baseline == 'codon')]
values = matrix(train, genes, 'gauss', 'allocation_gain').copy()
truth = params('gauss').index((.5, 'gauss_8'))
values[0, -1] += 1.e4
bootstrap = np.array([[8., 1., 1.], [3., 0., 0.]])
indices = choices(values, bootstrap)
assert indices[0, 0] == truth and indices[0, 1] == values.shape[1] - 1
assert indices[1, 0] == 0
print('Exact offsets, reversal, missing sites, nested selection and planted width and slope verified.')
