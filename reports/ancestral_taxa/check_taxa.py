"""Independent checks for the two-panel comparison and transfer of static site weights."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate_taxa import METRICS, PANELS, effects, frequencies
from predict import KEY, adjusted, oriented, parent_distance, projections, site_average


def check_paired():
    rng = np.random.default_rng(4102)
    x = rng.normal(size=(2, 6, len(METRICS)))
    x[0, 0, 1] = np.nan
    x[1, 4, 1] = np.nan
    x[0, :, 2] = np.nan
    x[1, :, 3] = x[0, :, 3] + 1.
    sample = np.random.default_rng(91183).integers(6, size=(301, 6))
    weights = frequencies(6, np.random.default_rng(91183), 301)
    found = list(effects(dict(zip(PANELS, x, strict=True)), weights))
    expected = [*x, x[1] - x[0]]
    for row in found:
        index = [*PANELS, 'other_minus_mammals'].index(row['panel'])
        v = expected[index][:, METRICS.index(row['metric'])]
        valid = v[np.isfinite(v)]
        assert len(valid) == row['genes'] == 6 - row['undefined']
        if not len(valid):
            assert np.isnan([row['mean'], row['low'], row['high']]).all()
            continue
        means = [np.nanmean(b) for b in v[sample] if np.isfinite(b).any()]
        np.testing.assert_allclose([row['low'], row['high']], np.quantile(means, [.025, .975]))
        np.testing.assert_allclose(row['mean'], valid.mean())
    assert len(found) == 3 * len(METRICS)


def check_static():
    rng = np.random.default_rng(188)
    n, length = 10, 18
    group = np.array([(i, j) for i in range(4) for j in range(i, 4)])
    valid = rng.random((n, length)) > .2
    tv = rng.random(valid.shape)
    xyz = rng.normal(size=(length, 3)) * 6.
    xyz[7] = np.nan
    support = np.zeros_like(valid)
    effect, _ = oriented(tv, valid, xyz, group, np.zeros((2, n, length)), support=support)
    # Sum over eligible pairs from this panel, ignoring unsupported
    # triplets without dropping legitimate zero effects.
    expected = np.full((n, length), np.nan)
    for k in range(n):
        for i in range(length):
            total = 0.
            mass = 1.
            for lag in range(3, min(i + 1, length - i)):
                left, right = i - lag, i + lag
                ids = [i, left, right]
                if valid[k, ids].all() and np.isfinite(xyz[ids]).all():
                    a, b = [np.exp(-np.linalg.norm(xyz[i] - xyz[j])**2 / 128.) for j in [left, right]]
                    total += (a - b) * (tv[k, right] - tv[k, left])
                    mass += a + b
                    expected[k, i] = total / mass
    np.testing.assert_array_equal(support, np.isfinite(expected))
    np.testing.assert_allclose(effect['raw'], np.nan_to_num(expected), atol=1.e-15)
    frozen = site_average(effect['raw'], support)
    reference = [np.nanmean(col) if np.isfinite(col).any() else 0. for col in expected.T]
    np.testing.assert_allclose(frozen, reference, atol=1.e-15)
    assert np.isclose(site_average(np.array([[0.], [1.], [8.]]), np.array([[1], [1], [0]], bool))[0], .5)

    # Another panel with different support. Compare held-out pair sums
    # and the conditional site score directly to normalized probabilities.
    base, obs = rng.random((5, length)), rng.random((5, length))
    field = frozen[None, :] * support[:5]
    pred, gain = adjusted(base, obs, field, -4.)
    direct = base * np.exp(-4. * field)
    direct *= base.sum() / direct.sum()
    updated = direct / direct.sum(axis=1, keepdims=True)
    prior = base / base.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(pred, direct.sum(axis=1))
    np.testing.assert_allclose(gain, np.sum(obs * np.log(updated / prior), axis=1), atol=1.e-14)


def check_missing(fits):
    """Confirm that two fully masked nonmammalian codon columns do not enter the contrasts."""
    for gene, position in [('GAPDH', 2), ('PKM', 126)]:
        root = fits.resolve() / gene
        seq = [s for s in (root / 'tips.fa').read_text().splitlines() if not s.startswith('>')]
        missing = np.all([[s[i:i+3] == '---' for i in range(0, len(s), 3)] for s in seq], axis=0)
        np.testing.assert_array_equal(np.flatnonzero(missing) + 1, [position])
        with TemporaryDirectory() as tmp, chdir(tmp), Path('projection.log').open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            frame, y, codon, _, info, n, _ = projections(root)
            _, valid = parent_distance(info.aa_parent[info.aa_rows], frame[KEY].to_numpy())
        for values in [y, codon, n, valid]:
            assert not np.any(values[:, missing])
        print(gene, position, 'has zero event mass and no parental comparisons.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path)
    args = parser.parse_args()
    check_paired()
    check_static()
    if args.fits:
        check_missing(args.fits)
    print('Paired gene draws, static transfer and site scores verified.')
