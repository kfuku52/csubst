"""Tests for clade exclusion and log-score differences on fixed model projections."""
import numpy as np
import pandas as pd

from evaluate_panel import expectation_change
from fit import VIEWS, EFFECTS, agreement, predict


def sample():
    rng = np.random.default_rng(50128)
    i, j = np.triu_indices(12, k=1)
    shape = (len(i), 10)
    cb = pd.DataFrame(dict(branch_id_1=i, branch_id_2=j, dist_bl=(j-i)/12, terminal=j<9, sisters=(i//2 == j//2),
                           fold_a=i//3, fold_b=j//3, OCSany2spe=rng.uniform(.1, 1., len(i)),
                           codon_ECS=rng.uniform(.1, 1., len(i)), joint_ocs=rng.uniform(.1, 1., len(i)),
                           joint_ecs=rng.uniform(.1, 1., len(i))))
    data = {k: rng.uniform(.001, .05, shape) for k in
            ['observed_n', 'expected_n', 'separate_n', 'separate_ecn', 'separate_gap']}
    data['maximum_n'] = 2 * data['expected_n']
    x = {m: rng.uniform(0., .8, shape) for m in ('contact', 'sequence', 'shuffle', 'global')}
    return cb, data, x


def check():
    cb, data, x = sample()
    maps = agreement(x)
    # Holding out two entire groups excludes pairs meeting just one of those groups too.
    affected = (cb.fold_a.isin([0, 2]) | cb.fold_b.isin([0, 2])).to_numpy()
    scored = (cb.fold_a == 0) & (cb.fold_b == 2)
    other, modified = cb.copy(), {k: v.copy() for k, v in data.items()}
    for k in ('observed_n', 'separate_n'):
        modified[k][affected] *= .01
    other.loc[affected, ['OCSany2spe', 'joint_ocs']] *= 70.
    results = {}
    for view in VIEWS:
        result, fits = predict(view, cb, data, x, maps)
        altered, params = predict(view, other, modified, x, maps)
        results[view] = result
        columns = ['codon:' + k for k in EFFECTS]
        pd.testing.assert_frame_equal(result.loc[scored, columns], altered.loc[scored, columns], check_exact=True)
        job = (fits.fold_a == 0) & (fits.fold_b == 2)
        pd.testing.assert_frame_equal(fits[job], params[job], check_exact=True)
        assert (np.abs(result[columns] - altered[columns]).to_numpy() > 1.e-8).any()
    a, b = results['joint_observed'], results['joint_both']
    change = expectation_change(a, b, 'none')
    y = data['observed_n']
    obs_s = cb.joint_ocs.to_numpy()
    n = y.sum(axis=1)

    def direct(est, syn):
        total = est.sum(axis=1)
        p = total / (total + syn)
        return np.array([(n @ np.log(total) - total.sum()) / n.sum(),
                         (obs_s @ np.log(syn) - syn.sum()) / obs_s.sum(),
                         (n @ np.log(p) + obs_s @ np.log(1-p)) / n.sum(),
                         (y * np.log(est / total[:, None])).sum() / n.sum()])

    diff = direct(data['expected_n'], cb.joint_ecs.to_numpy()) - direct(data['separate_ecn'], cb.codon_ECS.to_numpy())
    np.testing.assert_allclose([change[k] for k in ('n_count', 's_count', 'odds', 'allocation')], diff, atol=1.e-13)
    same = b.assign(base_allocation_change=0.)
    for method in ['none', *EFFECTS]:
        gains = expectation_change(same, same, method)
        np.testing.assert_allclose(list(gains.values()), 0., atol=1.e-14)
    print('Held-out perturbations changed no focal predictions. Four score differences agree with direct scoring.')


if __name__ == '__main__':
    check()
