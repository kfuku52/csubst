"""Compare pair derivatives and pooled fits with direct calculations on unpadded inputs."""
import numpy as np
from scipy.optimize import minimize

from traits import LIMIT, MODELS, NAMES, expected, normalize
from learn_traits import estimates, key
from learn import PENALTY


def simulated(rng):
    n, sites = rng.integers(19, 31), 40
    y = rng.exponential(size=n)
    b = rng.exponential(size=(n, sites))
    x = rng.uniform(-.5, .5, size=(sites, len(NAMES)))
    active = rng.random(b.shape) > .15
    y[0], b[0] = 0., 0.
    active[1] = False
    groups = rng.integers(4, size=n)
    groups[:4] = np.arange(4)
    values = expected(b, active, x)
    np.testing.assert_array_equal(values[:2], 0.)
    z = rng.normal(size=len(NAMES))

    def response(h):
        return np.log((b[1:] * np.where(active[1:], np.exp(h * (x @ z)), 1.)).sum(axis=1))

    derivative = (response(1.e-5) - response(-1.e-5)) / 2.e-5
    np.testing.assert_allclose(values[1:] @ z, derivative, atol=1.e-10, rtol=1.e-8)
    return dict(codon=b.sum(axis=1), codon_x=values, OCNany2spe=y, group=groups)


def loss(beta, records, skip, names):
    parts = []
    for name, row in records.items():
        if name == skip:
            continue
        y, b = row['OCNany2spe'], row['codon']
        z = row['codon_x'][:, names] @ beta
        gain = 0.
        for fold in np.unique(row['group']):
            use = (row['group'] == fold) & (b > 0.)
            if not use.any():
                continue
            original = b[use] / b[use].sum()
            proposal = b[use] * np.exp(z[use])
            gain += y[use] @ np.log(proposal / proposal.sum() / original)
        parts.append(gain / y.sum())
    return .5 * PENALTY * beta @ beta - np.mean(parts)


def check():
    rng = np.random.default_rng(251107)
    data = {k: simulated(rng) for k in 'ABCD'}
    result = list(estimates(data, 'codon'))
    assert len(result) == len(MODELS) * (len(data) + 1)
    for r in result:
        columns = key(r['model'])
        independent = minimize(loss, np.zeros(len(columns)), args=(data, r['heldout'], columns),
                               method='SLSQP', bounds=[(-LIMIT, LIMIT)] * len(columns), options={'ftol': 1.e-13})
        assert independent.success
        np.testing.assert_allclose(r['training_gain'], -independent.fun, rtol=0., atol=1.e-11)
        original = data.get(r['heldout'], data['A'])
        b, g = original['codon'], original['group']
        beta = np.array([r[k] for k in NAMES])
        tilt = original['codon_x'] @ beta
        prediction = normalize(b, b * np.exp(tilt), g)
        offset = rng.normal(size=4)[g]
        np.testing.assert_allclose(normalize(b, b * np.exp(tilt + offset), g), prediction, rtol=1.e-12)
        np.testing.assert_array_equal(prediction > 0., b > 0.)
    print('Verified directional derivatives, empty pairs, fold normalization and 25 independent optima.')


if __name__ == '__main__':
    check()
