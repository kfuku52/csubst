"""Numerical checks for transferring the site model in one focal-set analysis."""
from pathlib import Path

import numpy as np
import pandas as pd

from site_packing import BASES, DIRECTIONS, Packing, Transfer, frozen
from site_background import Background
from apply_pairs import frozen_pairs
from compose import Fold
from predict_composition import proposed


def numerical():
    rng = np.random.default_rng(343163)
    all_genes, metadata = frozen(None)
    pair_weights = frozen_pairs()
    held, audit = frozen('ALDOA')
    assert metadata['training_genes'] == 37 and audit['training_genes'] == 36
    for key in BASES:
        assert sorted(all_genes[key]) == sorted(DIRECTIONS)
        assert not np.array_equal(held[key]['VAP'], all_genes[key]['VAP'])
    try:
        frozen('not-in-the-study')
    except ValueError:
        pass
    else:
        raise AssertionError('Unexpected held-out gene accepted.')
    for i in range(24):
        n = 42
        xyz = rng.normal(size=(n, 3)) * 8.
        xyz[rng.choice(n, 5 if i else n, replace=False)] = np.nan
        test = rng.random(33) < .35
        distance = rng.random((len(test), n))
        valid = rng.random(distance.shape) > .1
        field = Background.fit(distance, valid, xyz, test)
        transfer = Transfer(all_genes)
        model = Packing.fit(distance, valid, xyz, test, field, transfer)
        if not i:
            assert not model.active.any() and not model.ranks.any()
        changed = distance.copy()
        changed[test] = rng.random(distance[test].shape)
        check = Background.fit(changed, valid, xyz, test)
        after = Packing.fit(changed, valid, xyz, test, check, Transfer(all_genes, pair_weights))
        np.testing.assert_array_equal(model.ranks, after.ranks)
        np.testing.assert_array_equal(model.active, after.active)
        y, b = rng.exponential(size=(2, test.sum(), n))
        b[0], y[0] = 0., 0.
        fold = Fold(np.arange(len(b)), model.ranks, model.active)
        assert model.apply('N_moment', b, y) == ({}, [])
        for key in BASES:
            values, coefs = model.apply(key, b, y)
            extended, more = after.apply(key, b, y)
            assert len(more) == 6
            traits = after.transfer.traits[-1]
            assert traits.baseline.eq(key).all()
            np.testing.assert_array_equal(traits.decay_global, b.sum(axis=1))
            for name, row in zip(DIRECTIONS, coefs, strict=True):
                expected, allocation, _ = proposed(b, y, [fold], all_genes[key][name])
                np.testing.assert_allclose(values['packing_' + name], expected, atol=1.e-13)
                np.testing.assert_array_equal(values['packing_' + name], extended['packing_' + name])
                z = model.ranks[:, :4] @ pair_weights[key][name]
                means = np.array([a @ np.where(s, z, 0.) / a.sum() if a.sum() else 0.
                                  for a, s in zip(b, model.active, strict=True)])
                proposed_count = b.sum(axis=1) * np.exp(means)
                proposed_count *= b.sum() / proposed_count.sum()
                np.testing.assert_allclose(extended['pair_' + name], proposed_count, atol=1.e-13)
                np.testing.assert_allclose(allocation.sum()/y.sum(), row['allocation_gain_global'], atol=1.e-13)
                if not i:
                    np.testing.assert_array_equal(expected, b.sum(axis=1))
        table = pd.concat(transfer.sites)
        for (label, name), data in table.groupby(['baseline', 'model']):
            eta = data.log_tilt.to_numpy()
            test_values = []
            for pair, mask in zip(b, field.eligible, strict=True):
                tilted = pair * np.exp(eta * mask)
                test_values.append(tilted * (pair.sum()/tilted.sum() if tilted.sum() else 1.))
            np.testing.assert_allclose(data.fixed_pair_n, np.sum(test_values, axis=0), rtol=1.e-12)
    print('Verified 144 site and 144 pair predictions, held-out genes, eligibility, counts and site allocations.')


def compare(original, expanded, prefix):
    from audit_output import audit
    for gene in ['PGK', 'PEPC']:
        before = pd.read_table(original / gene / 'pairs.tsv.gz')
        after = pd.read_table(expanded / gene / 'pairs.tsv.gz')
        same = after[~after.adjustment.str.startswith(prefix)].reset_index(drop=True)
        pd.testing.assert_frame_equal(before, same, check_exact=True)
        pairs, methods = audit(original / gene)
        assert audit(expanded / gene) == (pairs, methods + 6)
        print(gene, pairs, 'pairs matched exactly on all earlier', methods, 'methods')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('ORIGINAL', 'EXPANDED'))
    parser.add_argument('--compare-pairs', nargs=2, type=Path, metavar=('PACKING', 'DIRECT'))
    args = parser.parse_args()
    numerical()
    if args.compare:
        compare(*args.compare, 'packing_')
    if args.compare_pairs:
        compare(*args.compare_pairs, 'pair_')
