"""Estimate N matches using only background branches to fit divergence effects."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from csubst import empirical_urn as urn, ete

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
from calibration import calibrate, features, parent_distance
from prepare import KEY, load, matches, urn_profiles
from prior import coincidence_factor

EFFECTS = {'contact': ['contact'], 'within_contact': ['contact'], 'sequence': ['sequence'],
           'shuffle': ['shuffle'], 'global': ['global'], 'global_all': ['global_all'],
           'global_block': ['global_block'], 'tree': ['tree'], 'global_contact': ['global', 'contact']}


def divergence(parent, pairs, edges, distance):
    x = features(parent, pairs, edges)
    tv, valid = parent_distance(parent, pairs)
    total = tv.sum(axis=1, keepdims=True)
    count = valid.sum(axis=1, keepdims=True)
    denom = count - valid
    x['global_all'] = np.divide(total - tv, denom, out=np.full_like(tv, -1.), where=denom > 0)
    block = np.full_like(tv, -1.)
    for loc in np.array_split(np.arange(tv.shape[1]), 8):
        # Use only columns outside this contiguous eighth of the alignment.
        n = count - valid[:, loc].sum(axis=1, keepdims=True)
        block[:, loc] = np.divide(total - tv[:, loc].sum(axis=1, keepdims=True), n,
                                  out=np.full_like(total, -1.), where=n > 0)
    x['global_block'] = block
    x['tree'] = np.where(x['global'] >= 0, distance[:, None], -1.)
    return x, (total / np.maximum(count, 1)).ravel()


def fit_effects(obs, e, features, test):
    predictions = {}
    slopes = {}
    for name, keys in EFFECTS.items():
        fit = calibrate(obs[~test], e[~test], [features[k][~test] for k in keys],
                        condition_pairs=name == 'within_contact')
        adjusted = e * fit.factors([features[k] for k in keys])
        np.testing.assert_allclose(adjusted[~test].sum(axis=0), e[~test].sum(axis=0), rtol=1e-10, atol=1e-12)
        predictions[name] = adjusted.sum(axis=1)
        slopes[name] = fit.beta
    return predictions, slopes


def counts(root, pairs):
    frames = []
    for model in ('urn', 'codon'):
        cb = pd.read_table(root / model / 'csubst_cb_2.tsv').set_index(KEY)
        if not cb.index.is_unique:
            raise ValueError(f'Duplicate branch pair in the {model} table.')
        frames.append(cb.loc[pd.MultiIndex.from_arrays(pairs.T, names=KEY)])
    urn_cb, codon_cb = frames
    common = ['dist_bl', 'OCNany2spe', 'OCSany2spe']
    np.testing.assert_array_equal(urn_cb.dist_bl, urn_cb.dist_parent_bl)
    np.testing.assert_allclose(urn_cb[common], codon_cb[common], rtol=1e-10, atol=1e-13)
    return dict(distance=urn_cb.dist_bl.to_numpy(), obs_n=urn_cb.OCNany2spe.to_numpy(),
                obs_s=urn_cb.OCSany2spe.to_numpy(), ecs=urn_cb.ECSany2spe.to_numpy(),
                codon_ecs=codon_cb.ECSany2spe.to_numpy(), codon=codon_cb.ECNany2spe.to_numpy(),
                empirical_all=urn_cb.ECNany2spe.to_numpy())


def predict(root, args, sc):
    pairs, test = sc.pairs, sc.test
    out = counts(root, pairs)
    g, data, pooled, n = load([*args, '--max_arity', '3'])
    tips = {int(ete.get_prop(t, 'numerical_label')): t.name for t in ete.iter_leaves(g['tree'])}
    if sc.tips != tips:
        raise ValueError('Unexpected change in branch labels.')
    ids = g['_asrv_training_ids']
    train = np.setdiff1d(ids, sc.focal)
    assert np.isin(pairs[~test], train).all() and not np.isin(pairs[test], train).any()
    obs = g['_endpoint_tensors']['N'].project('any2spe').toarray()
    y = matches(obs.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1), pairs)
    np.testing.assert_allclose(y.sum(axis=1), out['obs_n'], rtol=1.e-9, atol=1.e-12)
    baseline = matches(urn_profiles(g, data, ids, pooled.n_rate), pairs)
    np.testing.assert_allclose(baseline.sum(axis=1), out['empirical_all'], rtol=1.e-9, atol=1.e-12)
    rate, weight = urn.fit_site_rates(n[train], data.eligible[train])
    e = matches(urn_profiles(g, data, train, rate), pairs)
    out['N'] = e.sum(axis=1)
    e *= coincidence_factor(rate, weight, n[train].sum())
    out['N_moment'] = e.sum(axis=1)
    x, out['tv'] = divergence(data.aa_parent[data.aa_rows], pairs, sc.edges, out['distance'])
    adjusted, slopes = fit_effects(y, e, x, test)
    out.update(adjusted)
    for name, value in out.items():
        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError(f'Invalid {name} values.')
    out.update({'beta_' + name: beta for name, beta in slopes.items()})
    out['weight'] = weight
    return out
