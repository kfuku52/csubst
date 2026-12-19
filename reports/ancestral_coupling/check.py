"""Independent algebra and holdout checks for the shared destination calculation."""
import numpy as np

from coupling import MAPS, agreement, allocation_gain, calibrate, components, fit


def checks():
    # Source rows have distinct totals and different conditional destination distributions.
    u = np.array([.6, .3, .1])
    v = np.array([.3, .2, .5])
    common = np.minimum(u, v)
    high = np.diag(common) + np.outer(u - common, v - common) / (1. - common.sum())
    independent = np.outer(u, v)
    p = np.array([[u * .4, u * .6, u * 0.], [v * .8, u * .3, v]])
    pairs = np.array([[0, 1], [1, 0]])
    moment = np.array([1., 2., 1.1])
    base, gap = components(p, pairs, moment, chunk=1)
    np.testing.assert_allclose(base[0], [.4 * .8 * (u @ v), .6 * .3 * (u @ u) * 2., 0.])
    np.testing.assert_allclose((base + gap)[0], [.4 * .8 * .6, .6 * .3 * 2., 0.])
    np.testing.assert_array_equal(base[0], base[1])
    np.testing.assert_array_equal(gap[0], gap[1])
    for left, right in zip((base, gap), components(p[:, :, [1, 2, 0]], pairs, moment), strict=True):
        np.testing.assert_allclose(left, right, atol=1.e-15)
    for alpha in (0., .1, .5, 1.):
        mixture = alpha * high + (1. - alpha) * independent
        np.testing.assert_allclose(mixture.sum(axis=1), u)
        np.testing.assert_allclose(mixture.sum(axis=0), v)
        np.testing.assert_allclose(.4 * .8 * mixture.trace(), base[0, 0] + alpha * gap[0, 0])
    for inputs, status in [((4, 0, 1, 1, 0), 'no_s'), ((4, 3, 0, 1, 0), 'no_s'),
                           ((4, 2, 1, 1, 0), 'no_gap'), ((4, 2, 1, 3, 2), 'lower'),
                           ((4, 2, 3, 1, 2), 'upper'), ((4, 2, 1, 1, 4), 'interior')]:
        actual = fit(*inputs)
        assert actual.status == status
        if status == 'interior':
            np.testing.assert_allclose(actual.value, .25)
    x = {name: np.array([[.5, 0., -1.], [.5, 0., -1.]]) for name in MAPS if name != 'constant'}
    maps = agreement(x)
    np.testing.assert_array_equal(maps['constant'][0], [1., 1., 0.])
    np.testing.assert_array_equal(maps['global'][0], [.5, 1., 0.])
    train = np.array([True, False])
    target = base + .35 * gap * maps['contact']
    y, z = target.sum(axis=1), np.ones(len(pairs))
    scale, values = calibrate(base, gap, maps, train, (y, z, z))
    np.testing.assert_allclose(values['contact'].value, .35)
    np.testing.assert_allclose(base[train].sum() * scale, target[train].sum())
    y[~train] += 200.
    assert (scale, values) == calibrate(base, gap, maps, train, (y, z, z))
    np.testing.assert_allclose(allocation_gain(target, base, base * scale), 0., atol=1.e-15)
    assert (allocation_gain(target, base, target) > 0.).all()
    for fn, args in [(fit, (0., 1., 1., -1., 1.)), (components, (-p, pairs)),
                     (agreement, ({**x, 'global': np.zeros_like(x['global'])},))]:
        try:
            fn(*args)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input was accepted')
    print('Coupling bounds, marginals, support, calibration and site scores passed.')


if __name__ == '__main__':
    checks()
