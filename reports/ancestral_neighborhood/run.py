"""Cross-fit the ancestral neighborhood adjustment. All work products stay in the run directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from csubst.omega_statistics import _calc_raw_omega, _calc_raw_rate
from calibration import calibrate, features

HERE = Path(__file__).resolve().parent
MODELS = ['contact', 'sequence', 'shuffle', 'global', 'global+contact', 'global+sequence',
          'tree', 'tree+contact', 'within_contact', 'within_sequence']
BASES = ['N', 'NS', 'codon']


def fold_result(root, groups, observed, codon, x, job):
    i, j = job
    train = ~np.isin(groups, job).any(axis=1)
    test = (groups == job).all(axis=1)
    assert train.any() and test.any() and not (train & test).any()
    local = train[train | test]
    y, y_test = observed[train], observed[test]
    out = pd.DataFrame(index=np.flatnonzero(test))
    coefficients = []
    prefix = root / f'{i}-{j}'
    training = {key: value[train] for key, value in x.items()}
    testing = {key: value[test] for key, value in x.items()}
    for base in BASES:
        if base == 'codon':
            e, original = codon[train], codon[test]
        else:
            counts = np.load(f'{prefix}-{base}.npy')
            e, original = counts[local], counts[~local]
            del counts
        variants = {base: original}
        if base == 'N':
            variants['N_moment'] = original * np.load(f'{prefix}-factor.npy')
        for key, values in variants.items():
            out[key] = values.sum(axis=1)
        for model in MODELS:
            keys = model.removeprefix('within_').split('+')
            fit = calibrate(y, e, [training[k] for k in keys], condition_pairs=model.startswith('within_'))
            factor = fit.factors([testing[k] for k in keys])
            assert np.isfinite(factor).all() and (factor > 0).all()
            # Same per-site multiplicative moment changes site intercepts only.
            # The fitted conditional likelihood and its coefficients are shared.
            for key, values in variants.items():
                col = key + ':' + model
                out[col] = np.einsum('ij,ij->i', values, factor)
                out[col + ':allocation'] = (np.einsum('ij,ij->i', y_test, np.log(factor))
                                             - y_test.sum(axis=1) * np.log(out[col] / out[key]))
            coefficients.append(dict(dataset=root.name, fold=f'{i}-{j}', train=train.sum(), test=test.sum(),
                                     baseline=base, model=model, beta_first=fit.beta[0],
                                     beta_second=fit.beta[1] if len(keys) > 1 else 0.))
    print('Evaluated', root.name, i, j, flush=True)
    return out, coefficients


def run(root, jobs):
    cb = pd.read_table(root / 'pairs.tsv')
    edges = pd.read_table(HERE / (root.name + '.contacts.tsv'))
    ids = cb[['branch_id_1', 'branch_id_2']].to_numpy()
    groups = cb[['fold_a', 'fold_b']].to_numpy()
    x = features(np.load(root / 'parents.npy'), ids, edges)
    x['tree'] = np.where(x['contact'] >= 0, cb.dist_bl.to_numpy()[:, None], -1.)
    observed = np.load(root / 'observed.npy')
    codon = np.load(root / 'codon.npy')
    assert np.all(x['contact'][cb.dist_bl == 0] <= 1e-12)
    print(root.name, 'eligible fraction', (x['contact'] >= 0).mean(), flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lambda job: fold_result(root, groups, observed, codon, x, job),
                                np.unique(groups, axis=0)))
    values = pd.concat([v for v, _ in results], verify_integrity=True).sort_index()
    np.testing.assert_array_equal(values.index.to_numpy(), cb.index.to_numpy())
    assert np.isfinite(values.to_numpy()).all()
    out = pd.concat([cb, values], axis=1)
    out.to_csv(root / 'adjusted.tsv', sep='\t', index=False)
    # Pair scores use the ordinary CSUBST raw-count convention. Pooling
    # always uses all four count columns, even when a pair score is undefined.
    scores = cb[['branch_id_1', 'branch_id_2', 'dist_bl', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe']].copy()
    tol = 1.e-9
    syn = _calc_raw_rate(cb.OCSany2spe, cb.ECSany2spe, tol)
    for method in ['N', 'N:contact', 'N:within_contact', 'N:global', 'N:global+contact', 'N:tree']:
        label = method.replace(':', '_').replace('+', '_')
        scores['ECN_' + label] = out[method]
        scores['omegaC_' + label] = _calc_raw_omega(_calc_raw_rate(cb.OCNany2spe, out[method], tol), syn, tol)
    scores.to_csv(root.parent / f'{root.name}.pairs.tsv', sep='\t', index=False, na_rep='NA',
                  float_format='%.12g')
    return [row for _, coefs in results for row in coefs]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    rows = [row for name in ['PGK', 'PEPC'] for row in run(args.work / name, args.jobs)]
    pd.DataFrame(rows).to_csv(args.work / 'coefficients.tsv', sep='\t', index=False, float_format='%.10g')
