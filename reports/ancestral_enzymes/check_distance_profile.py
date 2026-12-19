"""Algebra, paired uncertainty and zero handling for the four-band diagnostic."""
import numpy as np
import pandas as pd

from distance_profile import QUARTILES, dispersion, enzyme, frequencies, paired

curved = np.array([1., -1., -1., 1.])
tilted = np.array([3., 1., -1., -3.])
np.testing.assert_array_equal(dispersion([2.] * 4), [0.] * 3)
np.testing.assert_allclose(dispersion(curved), [1., 0., 1.], atol=1.e-15)
np.testing.assert_allclose(dispersion(tilted), [np.sqrt(5.), np.sqrt(5.), 0.], atol=1.e-15)
np.testing.assert_allclose(dispersion(curved + tilted + 3.), [np.sqrt(6.), np.sqrt(5.), 1.])
np.testing.assert_allclose(dispersion(curved + tilted, tilted), [1., 0., 1.], atol=1.e-15)
np.testing.assert_allclose(dispersion(tilted, tilted), [0.] * 3)
assert np.isnan(dispersion([1., np.inf, 2., 3.])).all()
assert np.isnan(dispersion([1., 2., 3., 4.], [0., np.nan, 0., 0.])).all()

rng = np.random.default_rng(1882)
logs = rng.normal(size=(19, 5, 4))
rms = dispersion(logs, logs[:, :1])
np.testing.assert_allclose(rms[..., 0], np.std(logs - logs[:, :1], axis=-1), atol=1.e-15)
np.testing.assert_allclose(rms[..., 0]**2, np.sum(rms[..., 1:]**2, axis=-1), atol=1.e-15)
np.testing.assert_allclose(rms, dispersion(logs[..., ::-1], logs[:, :1, ::-1]), atol=1.e-15)

g = frequencies(3, rng, 500)
a = dispersion(np.stack([tilted, curved, tilted]))
b = dispersion(np.stack([tilted, 2. * curved, tilted]))
a[-1, :] = np.nan
results = list(paired(a, b, g))
total = results[0]
assert (total['valid'], total['undefined'], total['wins'], total['ties']) == (2, 1, 1, 1)
np.testing.assert_allclose([total['gain'], total['low'], total['high']], [.5, 0., 1.])

rows = []
for name in ['a', 'b', 'c']:
    for subset in ['all', 'terminal']:
        for model in ['none', 'contact', 'global', 'sequence', 'shuffle', 'constant']:
            values = np.ones(4) if model == 'contact' else np.exp(curved)
            if name == 'a':
                values[2] = 0.
            rows.append(dict(dataset=name, subset=subset, baseline='N_moment', model=model,
                             **dict(zip(QUARTILES, values, strict=True))))
sample = list(enzyme(pd.DataFrame(rows), 'bounded', ['a', 'b', 'c'], g))
assert len(sample) == 30
for row in sample:
    assert row['valid'] == 2 and row['undefined'] == 1
    np.testing.assert_allclose(row['gain'], float(row['component'] != 'linear'), atol=1.e-15)
print('Four-band tests passed.')
