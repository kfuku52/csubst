"""Direct site, pair, quartile and derivative checks of the known-rate experiment."""
from itertools import product

import numpy as np

from rate_oracle import GRID, contexts, evaluate, orientation, predictions


def direct(reference, response, z, test, band, syn):
    def score(gamma, mask):
        weights = reference[mask] * np.exp(gamma * z[mask])
        p = weights / weights.sum(axis=1, keepdims=True)
        y = response[mask]
        return (y * np.log(p)).sum() / y.sum()

    training = [score(g, ~test) for g in GRID]
    gamma = GRID[np.argmax(training)]
    base = reference[test].sum(axis=1)
    adjusted = (reference[test] * np.exp(gamma * z[test])).sum(axis=1)
    adjusted *= base.sum() / adjusted.sum()
    n = response[test].sum(axis=1)
    s = syn[test].sum(axis=1)

    def count(pred):
        return (n @ np.log(pred) - pred.sum()) / n.sum()

    def logratio(pred):
        def omega(k):
            mask = band == k
            sn = s[mask].sum()
            return (n[mask].sum() / pred[mask].sum()) / (sn / sn)

        return np.log(omega(0) / omega(3))

    epsilon = 1.e-5
    return dict(gamma=gamma, slope=(score(epsilon, test) - score(-epsilon, test)) / (2. * epsilon),
                train=max(training) - training[0], allocation_gain=score(gamma, test) - score(0., test),
                count_gain=count(adjusted) - count(base), original=logratio(base),
                corrected=logratio(adjusted), reduction=abs(logratio(base)) - abs(logratio(adjusted)))


def check():
    rng = np.random.default_rng(78910)
    xyz = rng.normal(size=(27, 3)) * 7.
    xyz[[1, 5, 22]] = np.nan
    linear = orientation(xyz)
    test = np.arange(23) % 2 == 0
    band = np.repeat(np.arange(4), 3)
    rng.shuffle(band)
    z = dict(contexts(rng.integers(0, 2, (len(test), len(xyz))), linear, test))
    for suffix in ['', '_swap']:
        np.testing.assert_allclose(z['centered' + suffix][~test].mean(axis=0), 0., atol=1.e-14)
        np.testing.assert_allclose(z['centered' + suffix] + z['background' + suffix],
                                   z['raw' + suffix], atol=1.e-14)
    hits = set()
    for sign, trial in product([-1., 0., 1.], range(6)):
        ref, syn = rng.uniform(.01, .2, (2, len(test), len(xyz)))
        x = list(z.values())[trial]
        obs = ref * np.exp(sign * x)
        count, mean = predictions(ref[None], x)
        scored = evaluate(obs, x, count[:, 0], mean[0], test, band, exact=sign == 0.)
        expected = direct(ref, obs, x, test, band, syn)
        assert scored['gamma'] == sign
        hits.add(sign)
        for key in expected:
            tol = 1.e-9 if key == 'slope' else 1.e-13
            np.testing.assert_allclose(scored[key], expected[key], rtol=0., atol=tol, err_msg=key)
    assert len(hits) == 3
    print('Verified all 18 fitted tilts, held-out scores, derivatives and four-count contrasts.')


if __name__ == '__main__':
    check()
