"""Recover joint site-level predictions from a fitted enzyme alignment."""
import argparse
from contextlib import chdir, redirect_stdout, redirect_stderr
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import endpoint, endpoint_io, fitted_model
from messages import joint_sites

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_coupling'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from coupling import components
from holdouts import projections, KEY

REPORTS = Path(__file__).resolve().parents[1]
OBS = ['OCNany2spe', 'OCSany2spe']
EXP = ['ECNany2spe', 'ECSany2spe']


def setup(g):
    state = g['state_cdn']
    parents, lengths = endpoint_io._tree_arrays(g, structural=False)
    rate, weight = endpoint_io.model_rates(g)
    pi = g.get('equilibrium_frequency', g.get('empirical_eq_freq'))
    model = endpoint.EndpointModel(parents, lengths, g['instantaneous_codon_rate_matrix'], pi, rate, weight)
    observed, _ = fitted_model.observation_masks(g['tree'], state)
    tips = {i: state[i] for i in model.leaves}
    missing = {i: ~observed[i] for i in model.leaves}
    membership = endpoint_io._mapping(g, 'AA', len(pi))
    amino = np.argmax(membership, axis=1)
    np.testing.assert_array_equal(membership, np.eye(membership.shape[1])[amino])
    return model, tips, amino, missing


def reference_pairs(cb):
    """Pick checks by geometry and branch type, without using outcomes."""
    subset = []
    for _, block in cb.groupby(['sisters', 'terminal']):
        ordered = block.sort_values(['dist_bl', *KEY])
        subset.extend(ordered.index[[0, len(ordered) // 2, -1]])
    return np.unique(subset)


def verify(cb, projected, reference, args, pairs, missing, eligible):
    sys.path.insert(0, str(REPORTS / 'omega_low_count_20261116'))
    from shared_expected import predicted_counts
    other = pd.read_table(reference / 'csubst_cb_2.tsv').set_index(KEY)
    if not other.index.is_unique:
        raise ValueError('Duplicate pair in the joint CLI output.')
    other = other.loc[pd.MultiIndex.from_arrays(pairs.T, names=KEY)]
    np.testing.assert_allclose(other[EXP], cb[['codon', 'codon_ECS']], rtol=1.e-9, atol=1.e-12)
    sums = np.stack([projected['observed_n'].sum(axis=1), projected['observed_s'].sum(axis=1)], axis=1)
    np.testing.assert_allclose(other[OBS], sums, rtol=1.e-9, atol=6.e-12)
    take = reference_pairs(cb)
    obs = np.abs(other[OBS].to_numpy() - sums).max()
    alternative = predicted_counts(*args, pairs[take], tip_missing=missing, eligible=eligible)
    expected = np.stack([projected['expected_n'].sum(axis=1), projected['expected_s'].sum(axis=1)], axis=1)
    np.testing.assert_allclose(alternative[0], cb[['codon', 'codon_ECS']].to_numpy()[take], rtol=1.e-9, atol=1.e-12)
    np.testing.assert_allclose(alternative[2], expected[take], rtol=1.e-9, atol=1.e-12)
    print('Checked observations', len(sums), 'max abs', obs, 'predictions', len(take),
          'max abs', np.abs(alternative[2] - expected[take]).max(), flush=True)


def project(root, reference=None, block_size=4):
    cb, y, codon, g, data, _, _ = projections(root, by_destination=True)
    pairs = cb[KEY].to_numpy()
    parents = data.parents[pairs]
    cb['sisters'] = parents[:, 0] == parents[:, 1]
    base, gap = components(codon, pairs)
    np.testing.assert_allclose(cb.codon, base.sum(axis=1), rtol=1.e-10, atol=1.e-13)
    model, tips, amino, missing = setup(g)
    np.testing.assert_array_equal(parents, model.parents[pairs])
    eligible = data.eligible
    np.testing.assert_array_equal(eligible, g['_endpoint_tensors']['S'].eligible)
    args = model, tips, amino
    print('Joint sites', len(pairs), 'pairs', y.shape[1], 'codons', flush=True)
    result = joint_sites(*args, pairs, eligible=eligible, missing=missing, block_size=block_size)
    if reference is not None:
        verify(cb, result, reference, args, pairs, missing, eligible)
    cb['joint_ocs'] = result.pop('observed_s').sum(axis=1)
    cb['joint_ecs'] = result.pop('expected_s').sum(axis=1)
    cb['joint_ocn'] = result['observed_n'].sum(axis=1)
    cb['joint_ecn'] = result['expected_n'].sum(axis=1)
    result.update(separate_n=y, separate_ecn=base, separate_gap=gap, parent=data.aa_parent[data.aa_rows])
    return cb, result


def save(root, out, reference, block_size):
    if out.exists() or not (root / 'complete').is_file():
        raise ValueError('Use a complete fitted gene and a fresh output directory.')
    out.mkdir()
    with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / 'projection.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        cb, result = project(root, reference, block_size)
    for name, values in result.items():
        np.save(out / f'{name}.npy', values)
    cb.to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.17g')
    print(root.name, len(cb), 'pairs verified.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--reference', type=Path, help='Directory with matching joint CLI outputs.')
    parser.add_argument('--names', nargs='+', default=['PGK', 'PEPC'])
    parser.add_argument('--block-size', type=int, default=4)
    options = parser.parse_args()
    options.work.mkdir(exist_ok=True)
    for gene in options.names:
        ref = options.reference.resolve() / gene / 'result' if options.reference else None
        save(options.fits.resolve() / gene, options.work.resolve() / gene, ref, options.block_size)
