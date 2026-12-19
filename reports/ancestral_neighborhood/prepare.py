"""Prepare site-level observed and expected N matches for paired clade holdouts."""
import argparse
from contextlib import chdir, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import cli, empirical_urn as urn, endpoint_io, epistasis, ete, omega, param, parser_misc, runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'structure_prior'))
from distance import search
from evaluate import KEY, blocks, load
from prior import coincidence_factor

HERE = Path(__file__).resolve().parent


def matches(profiles, pairs):
    out = np.empty((len(pairs), profiles.shape[1]))
    for start in range(0, len(pairs), 64):
        sl = slice(start, start + 64)
        a, b = pairs[sl].T
        out[sl] = np.einsum('bsd,bsd->bs', profiles[a], profiles[b])
    return out


def urn_profiles(g, data, training, profile):
    """Retain per-site inclusion probabilities from the same Wallenius calculation."""
    exposure = urn._parent_exposure(data, training, profile, data.eligible[training])
    routes = urn._route_rates(data.route_totals[training].sum(axis=0), exposure)
    ids = g['_asrv_training_ids']
    raw = (data.aa_parent[data.aa_rows[ids]] @ routes) * (profile * data.eligible[ids])[:, :, None]
    total = data.route_totals[ids].sum(axis=(1, 2))
    draws = urn._allocate_branch_totals(raw.sum(axis=1), total, 'N')
    out = np.zeros((*data.eligible.shape, len(routes)))
    for d in range(len(routes)):
        if draws[:, d].any():
            out[ids, :, d] = omega.wallenius_inclusion_profiles(raw[:, :, d], draws[:, d], g)
    return out


def codon_profiles(args, root):
    options = args.copy()
    options[options.index('urn')] = 'codon_model'
    i = options.index('--asrv')
    del options[i:i+2]
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp):
        g = param.get_global_parameters(cli._build_parser().parse_args(options))
        g = runtime.ensure_output_layout(g, create_dir=True)
        g = parser_misc.prepare_input_context(g, include_foreground=True, include_marginal=True,
                                              resolve_state_subset=True, prepare_state=True)
        endpoint_io.prepare(g)
        return g['_endpoint_reducers']['N']['projections']['any2spe'].toarray()


def prepare(root, args):
    # Request retention of the site projections. Only pairwise counts are scored.
    args = [*args, '--max_arity', '3']
    codon = codon_profiles(args, root)
    g, data, rates, n = load(args)
    obs = g['_endpoint_tensors']['N'].project('any2spe').toarray()
    train = g['_asrv_training_ids']
    fold = blocks(g['tree'], train, len(n))
    k = np.count_nonzero((fold >= 0) & (fold[data.parents] < 0))
    _, subtree, _ = epistasis.tree_layout(g['tree'], len(n), target_clades=k)
    np.testing.assert_array_equal(subtree < 0, fold < 0)
    leaf = np.zeros(len(n), dtype=bool)
    for node in ete.iter_leaves(g['tree']):
        leaf[int(ete.get_prop(node, 'numerical_label'))] = True
    urn_cb, codon_cb = [pd.read_table(root / model / 'csubst_cb_2.tsv').sort_values(KEY).reset_index(drop=True)
                        for model in ('urn', 'codon_model')]
    np.testing.assert_array_equal(urn_cb[KEY], codon_cb[KEY])
    common = ['dist_bl', 'OCNany2spe', 'OCSany2spe']
    np.testing.assert_allclose(urn_cb[common], codon_cb[common], rtol=1e-10, atol=1e-13)
    ids = urn_cb[KEY].to_numpy()
    keep = np.isin(ids, train).all(axis=1) & (fold[ids] >= 0).all(axis=1)
    pairs = ids[keep]
    cb = urn_cb.loc[keep, KEY + common + ['ECSany2spe']].copy().reset_index(drop=True)
    cb['codon_ECS'] = codon_cb.ECSany2spe.to_numpy()[keep]
    cb[['subtree_a', 'subtree_b']] = subtree[pairs]
    cb['terminal'] = leaf[pairs].all(axis=1)
    groups = np.sort(fold[pairs], axis=1)
    cb[['fold_a', 'fold_b']] = groups
    cb.to_csv(root / 'pairs.tsv', sep='\t', index=False)
    np.save(root / 'parents.npy', data.aa_parent[data.aa_rows])
    for label, matrix, reference in [('observed', obs, urn_cb.OCNany2spe), ('codon', codon, codon_cb.ECNany2spe)]:
        profile = matrix.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1)
        counts = matches(profile, pairs)
        np.testing.assert_allclose(counts.sum(axis=1), reference.to_numpy()[keep], rtol=1e-9, atol=1e-12)
        np.save(root / f'{label}.npy', counts)
    pooled = matches(urn_profiles(g, data, train, rates.n_rate), pairs)
    np.testing.assert_allclose(pooled.sum(axis=1), urn_cb.ECNany2spe.to_numpy()[keep], rtol=1e-9, atol=1e-12)
    checks = {'N': 0., 'NS': 0., 'N_moment': 0.}
    for i, j in np.unique(groups, axis=0):
        training = train[(fold[train] >= 0) & ~np.isin(fold[train], [i, j])]
        fit = ~np.isin(groups, [i, j]).any(axis=1)
        test = (groups == [i, j]).all(axis=1)
        assert not np.intersect1d(training, pairs[test]).size and np.isin(pairs[fit], training).all()
        select = fit | test
        for label, events in [('N', n), ('NS', data.ns_counts)]:
            rate, w = urn.fit_site_rates(events[training], data.eligible[training])
            counts = matches(urn_profiles(g, data, training, rate), pairs[select])
            checks[label] += counts[test[select]].sum()
            np.save(root / f'{i}-{j}-{label}.npy', counts)
            if label == 'N':
                factor = coincidence_factor(rate, w, events[training].sum())
                checks['N_moment'] += (counts[test[select]] * factor).sum()
                np.save(root / f'{i}-{j}-factor.npy', factor)
    ref = pd.read_table(HERE.parent / 'structure_prior/real.tsv')
    ref = ref[(ref.dataset == root.name) & (ref.train == 'full')].set_index('method')
    for label, value in checks.items():
        assert len(pairs) == ref.at[label, 'pairs']
        np.testing.assert_allclose(value, ref.at[label, 'ecn'], rtol=1.e-9)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work.resolve()
    for name in ['PGK', 'PEPC']:
        root = work / name
        args = search(root)
        with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'prepare.log').open('w') as log, redirect_stdout(log):
            prepare(root, args)
        print('Verified site projections and clade holdouts for', name, flush=True)
