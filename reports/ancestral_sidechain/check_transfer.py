"""Analytical and simulated controls for atom geometry and gene-level transfer."""
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from geometry import MAPS, contact_maps, controls, sidechain
from transfer import BASES, GRID, TERMS, adjusted, curves, local_features
from evaluate_transfer import choices, evaluate, frequencies, matrix, read


def geometry():
    class Residue(list):
        resname = 'ASN'

    sample = Residue(SimpleNamespace(name=k, element=k[0]) for k in ['N', 'C', 'O', 'CA', 'CB', 'ND2', 'H', 'D'])
    assert [a.name for a in sidechain(sample)] == ['CB', 'ND2']
    gly = type('Gly', (dict,), dict(resname='GLY'))(CA=sample[3])
    assert sidechain(gly) == [sample[3]]
    sites = np.arange(16)
    xyz = np.column_stack([sites * 12., np.zeros((16, 2))])
    xyz[6] = [8., 0., 0.]
    xyz[10] = [0., 8., 0.]
    atoms = xyz.copy()
    atoms[6] = [4.5, 0., 0.]
    atoms[10] = [0., 4.50001, 0.]
    positions = np.append(sites, 9)
    atoms = np.vstack((atoms, [0., 4., 0.]))
    side, ca, ok = contact_maps(len(sites), sites, xyz, positions, atoms)
    np.testing.assert_array_equal(np.flatnonzero(side[0]), [6, 9])
    np.testing.assert_array_equal(np.flatnonzero(ca[0]), [6, 10])
    a, _ = controls(side, ca, ok)
    b, _ = controls(side, ca, ok)
    for key in MAPS:
        np.testing.assert_array_equal(a[key], b[key])
    # At position 0 the exact assignment can be solved by exhaustive matching.
    other = np.flatnonzero(ok[0] & ~side[0] & ~ca[0])
    minimum = min(abs(i - 6) + abs(j - 9) for i, j in permutations(other, 2))
    assert np.abs(np.flatnonzero(a['matched'][0]) - np.array([6, 9])).sum() == minimum
    parent = np.eye(2)[np.zeros((2, len(sites)), dtype=int)]
    parent[1, 6] = [0., 1.]
    x, mask = local_features(parent, np.array([[0, 1]]), np.zeros((1, len(sites))), a)
    assert mask[0, 0] and x['matched_side'][0, 0] == -.5
    assert all((z[~mask] == 0).all() for z in x.values())


def fixture(gene, seed):
    rng = np.random.default_rng(seed)
    shape = 12, 16
    base = rng.uniform(.01, .05, size=shape)
    z = rng.uniform(-.8, .8, size=shape)
    y = base * np.exp(.5 * z)
    cb = pd.DataFrame(dict(OCNany2spe=y.sum(axis=1), OCSany2spe=rng.uniform(.2, .9, 12),
                           ECSany2spe=.45, codon_ECS=.55, terminal=np.arange(12) % 2 == 0, dist_bl=np.arange(12)))
    terms = {k: (z if k == 'matched_side' else np.zeros_like(z)) for k in TERMS}
    results = pd.DataFrame(curves(cb, y, {b: base for b in BASES}, terms))
    results['dataset'], results['source'] = gene, 'toy'
    e, gain = adjusted(base, y, z, .5)
    direct = y / y.sum(axis=1, keepdims=True)
    original = base / base.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(gain, (y * np.log(direct/original)).sum(axis=1), rtol=1.e-12, atol=1.e-15)
    np.testing.assert_allclose(e, y.sum(axis=1) * (base.sum()/y.sum()), rtol=1.e-13)
    base[0, 0] = 0.
    assert np.isnan(adjusted(base, y, z, 0.)[1][0])
    assert np.isnan(adjusted(base, y, z, .5)[1][0])
    return results


def check():
    geometry()
    names = ['a', 'b', 'c', 'd']
    with TemporaryDirectory() as tmp:
        for j, name in enumerate(names):
            fixture(name, 17+j).to_csv(Path(tmp) / (name+'.tsv'), sep='\t', index=False)
        data = read(Path(tmp), names)
    weights = frequencies(len(names), np.random.default_rng(11), 100)
    selected, contrasts, _ = evaluate(data, names, weights)
    recovered = selected[selected.evaluation == 'transfer']
    test = recovered[recovered.term == 'matched_side']
    assert (test.gamma == .5).all() and (test.allocation_gain > 0).all()
    assert (recovered[recovered.term != 'matched_side'].gamma == 0).all()
    primary = contrasts[(contrasts.evaluation == 'transfer') & (contrasts.candidate == 'matched_side') &
                        (contrasts.control == 'global') & (contrasts.metric == 'allocation_gain')]
    assert (primary['mean'] > 0).all()
    training = data[(data.subset == 'all') & (data.baseline == 'N_moment') & (data.term == 'matched_side')]
    values = matrix(training, names, 'allocation_gain')
    original = choices(values, weights)
    for i in range(len(names)):
        other = values.copy()
        other[i] = 1.e5 * np.arange(len(GRID))
        new = choices(other, weights)
        np.testing.assert_array_equal(new[:, i], original[:, i])
        for draw, row in zip(weights, new, strict=True):
            indices = np.repeat(np.arange(len(names)), draw.astype(int))
            expected = np.argmax(other[indices[indices != i]].sum(axis=0))
            assert row[i] == expected
    assert (choices(np.full_like(values, np.nan), weights) == 0).all()
    print('Matched controls and paired resampling verified. Recovered γ = 0.5 in all planted genes and 0 for ties.')


if __name__ == '__main__':
    check()
