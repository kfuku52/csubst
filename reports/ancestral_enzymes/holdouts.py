"""Predict pair and site counts for complete clade holdouts on each enzyme."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import empirical_urn as urn, ete

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
from calibration import calibrate, features
from prepare import KEY, blocks, codon_profiles, load, matches, urn_profiles
from evaluate import arguments
from prior import coincidence_factor

MODELS = ['contact', 'sequence', 'shuffle', 'global', 'global+contact', 'global+sequence',
          'tree', 'tree+contact']
BASES = ['N', 'N_moment', 'codon']


def projections(root, *, by_destination=False):
    cb = pd.read_table(root / 'counts.tsv')
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', root / 'tree.nwk', report)
    args[args.index('--random_seed')+1] = (root / 'complete').read_text().split()[1]
    args.extend(['--max_arity', '3'])
    codon = codon_profiles(args, root)
    g, data, rates, n = load(args)
    train = g['_asrv_training_ids']
    folds = blocks(g['tree'], train, len(n))
    leaf = np.zeros(len(n), dtype=bool)
    for node in ete.iter_leaves(g['tree']):
        leaf[int(ete.get_prop(node, 'numerical_label'))] = True
    ids = cb[KEY].to_numpy()
    keep = np.isin(ids, train).all(axis=1) & (folds[ids] >= 0).all(axis=1)
    pairs = ids[keep]
    cb = cb[keep].reset_index(drop=True)
    cb['terminal'] = leaf[pairs].all(axis=1)
    groups = np.sort(folds[pairs], axis=1)
    cb[['fold_a', 'fold_b']] = groups
    obs = g['_endpoint_tensors']['N'].project('any2spe').toarray()

    def by_site(raw, column):
        values = matches(raw.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1), pairs)
        np.testing.assert_allclose(values.sum(axis=1), cb[column], rtol=1.e-9, atol=1.e-12)
        return values

    obs = by_site(obs, 'OCNany2spe')
    codon_counts = by_site(codon, 'codon')
    # Use the same precision as the adjusted codon estimates, even on
    # very short branches where the CLI can round counts to zero.
    cb['codon'] = codon_counts.sum(axis=1)
    if by_destination:
        codon = codon.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1)
    else:
        codon = codon_counts
    pooled = matches(urn_profiles(g, data, train, rates.n_rate), pairs)
    np.testing.assert_allclose(pooled.sum(axis=1), cb.ECNany2spe, rtol=1.e-9, atol=1.e-12)
    return cb, obs, codon, g, data, n, folds


def adjustment(obs, expected, training, testing, variants, y):
    """Share the fitted beta when two baselines differ only by a fixed site factor."""
    for name in MODELS:
        keys = name.split('+')
        fit = calibrate(obs, expected, [training[k] for k in keys])
        factor = fit.factors([testing[k] for k in keys])
        if (factor <= 0.).any() or not np.isfinite(factor).all():
            raise ValueError('Nonpositive calibration.')
        ll = np.einsum('ij,ij->i', y, np.log(factor))
        result = {}
        for label, e in variants.items():
            pred = np.einsum('ij,ij->i', e, factor)
            original = e.sum(axis=1)
            ratio = np.divide(pred, original, out=np.ones_like(pred), where=original > 0)
            allocation = ll - y.sum(axis=1) * np.log(ratio)
            allocation[(original == 0) & (y.sum(axis=1) > 0)] = np.nan
            result[label + ':' + name] = pred
            result[label + ':' + name + ':allocation'] = allocation
        yield name, fit.beta, result


def estimate(root):
    cb, y, codon, g, data, n, folds = projections(root)
    pairs = cb[KEY].to_numpy()
    group = cb[['fold_a', 'fold_b']].to_numpy()
    ids = g['_asrv_training_ids']
    edges = pd.read_table(root / 'contacts.tsv')
    x = features(data.aa_parent[data.aa_rows], pairs, edges)
    x['tree'] = np.where(x['contact'] >= 0, cb.dist_bl.to_numpy()[:, None], -1.)
    cb['support'] = (x['contact'] >= 0).mean(axis=1)
    rows, coefficients = [], []
    for job in np.unique(group, axis=0):
        train = ids[(folds[ids] >= 0) & ~np.isin(folds[ids], job)]
        use = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        assert use.any() and test.any() and not (test & use).any()
        assert np.isin(pairs[use], train).all() and not np.isin(pairs[test], train).any()
        select = use | test
        rate, weight = urn.fit_site_rates(n[train], data.eligible[train])
        moment = coincidence_factor(rate, weight, n[train].sum())
        counts = matches(urn_profiles(g, data, train, rate), pairs[select])
        fitted, target = counts[use[select]], counts[test[select]]
        variants = {'N': target, 'N_moment': target * moment}
        predictions = {key: values.sum(axis=1) for key, values in variants.items()}
        training = {k: v[use] for k, v in x.items()}
        testing = {k: v[test] for k, v in x.items()}
        for base, e, values in [('N', fitted, variants), ('codon', codon[use], {'codon': codon[test]})]:
            for model, slopes, result in adjustment(y[use], e, training, testing, values, y[test]):
                predictions.update(result)
                coefficients.append(dict(gene=root.name, fold_a=job[0], fold_b=job[1], base=base,
                                         model=model, weight=weight, train=use.sum(), test=test.sum(),
                                         beta1=slopes[0], beta2=slopes[1] if len(slopes) > 1 else 0.))
        rows.append(pd.DataFrame(predictions, index=np.flatnonzero(test)))
    pred = pd.concat(rows, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(pred.index.to_numpy(), cb.index.to_numpy())
    return pd.concat([cb, pred], axis=1), pd.DataFrame(coefficients)


def run(root, out):
    if not (root / 'complete').is_file():
        raise ValueError(f'Incomplete fit in {root}')
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'holdout.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        results, slopes = estimate(root)
    out.mkdir()
    results.to_csv(out / 'heldout.tsv.gz', sep='\t', index=False, na_rep='NA', compression='gzip')
    slopes.to_csv(out / 'coefficients.tsv', sep='\t', index=False)
    print(root.name, len(results), 'held-out pairs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--gene')
    args = parser.parse_args()
    selected = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    names = [args.gene] if args.gene else selected[selected.status == 'included'].gene
    args.out.mkdir(exist_ok=True)
    for gene in names:
        run(args.fits.resolve() / gene, args.out.resolve() / gene)
