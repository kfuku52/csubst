"""Reconstruct urn inputs from each IQ-TREE fit and evaluate matched N expectations."""
import argparse
from contextlib import chdir, redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import xlogy

from csubst import cli, empirical_urn as urn, endpoint_io, epistasis, param, parser_misc, runtime
from prior import coincidence_factor, packing_feature, predict, shrink

HERE = Path(__file__).resolve().parent
KEY = ['branch_id_1', 'branch_id_2']
EXT = ['treefile', 'state', 'rate', 'iqtree', 'log']


def arguments(alignment, tree, report):
    return ['search', '--alignment_file', str(alignment), '--rooted_tree_file', str(tree),
            '--expectation_method', 'urn', '--asrv', 'empirical_all', '--drop_invariant_tip_sites', 'no',
            '--output_stat', 'any2spe', '--exclude_sister_pair', 'no', '--random_seed', '892',
            '--b', 'no', '--threads', '1', '--blas_threads', '1', '--float_digit', '17',
            *[arg for e in EXT for arg in ('--iqtree_' + e, str(report.with_suffix('.' + e)))]]


def load(args):
    g = param.get_global_parameters(cli._build_parser().parse_args(args))
    g = runtime.ensure_output_layout(g, create_dir=True)
    g = parser_misc.prepare_input_context(g, include_foreground=True, include_marginal=True,
                                          resolve_state_subset=True, prepare_state=True)
    endpoint_io.prepare(g)
    n, s = (g['_endpoint_tensors'][key] for key in 'NS')
    data, rates = urn.fit_all_branches(g, n, s)
    return g, data, rates, urn._event_totals(n, True)[0]


def summarize(cb, prediction):
    obs = cb.OCNany2spe.to_numpy()
    assert np.all(np.isfinite(prediction)) and np.all(prediction >= 0.)
    score = prediction - xlogy(obs, prediction)
    assert np.isfinite(score).all()
    return dict(pairs=len(cb), ocn=obs.sum(), ecn=prediction.sum(), pair_loss=score.sum(),
                ocs=cb.OCSany2spe.sum(), ecs=cb.ECSany2spe.sum())


def blocks(tree, train, size):
    # Keep whole subtrees intact while limiting imbalance on ladder-like trees.
    k = 5
    while True:
        _, group, _ = epistasis.tree_layout(tree, size, target_clades=k)
        counts = np.bincount(group[train] + 1, minlength=k + 1)[1:]
        if counts.max() <= len(train) / 5:
            break
        k += 1
    fold = np.full(size, -1)
    load = np.zeros(5, dtype=int)
    for clade in np.argsort(-counts, kind='stable'):
        destination = load.argmin()
        fold[group == clade] = destination
        load[destination] += counts[clade]
    print('Subtree blocks', k, 'fold sizes', load)
    return fold


def evaluate(root, thin=False):
    simulation = (root / 'truth.tsv').exists()
    if simulation:
        name = 'PEPC'
        report, = (root / 'iqtree').glob('*.iqtree')
        short = (root.parent / 'short.nwk').exists()
        args = arguments(root / 'tips.fa', root.parent / ('short.nwk' if short else 'tree.nwk'), report)
        cb = pd.read_table(root / 'pairs/csubst_cb_2.tsv').merge(pd.read_table(root / 'truth.tsv'),
                                                                on=KEY, validate='1:1')
        assert len(cb) == 276
    else:
        name = root.name
        aln = root / f'{name}.alignment.fa'
        args = arguments(aln, root / f'{name}.tree.nwk', root / f'{name}.alignment.fa.iqtree')
        if not (root / 'cached').exists():
            from subprocess import run, STDOUT
            import sys
            with (root / 'cached.log').open('w') as log:
                run([sys.executable, '-m', 'csubst', *args, '--outdir', 'cached'], check=True,
                    cwd=root, stdout=log, stderr=STDOUT)
        cb = pd.read_table(root / 'cached/csubst_cb_2.tsv')
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'eval.log').open('w') as log, redirect_stdout(log):
        g, data, pooled, n = load(args)
        train = g['_asrv_training_ids']
        site = pd.read_table(HERE / f'{name}.tsv')
        np.testing.assert_array_equal(site.site, np.arange(1, n.shape[1] + 1))
        predictors = {'N': np.zeros(len(site)), 'WCN': packing_feature(site.wcn),
                      'degree': packing_feature(site.degree), 'shuffle': packing_feature(site.wcn, True)}
        cb = cb[cb[KEY].isin(train).all(axis=1)].copy()
        pairs = cb[KEY].to_numpy()
        actual = predict(g, data, train, pairs, pooled.n_rate)
        np.testing.assert_allclose(actual, cb.ECNany2spe, rtol=1e-9, atol=1.e-12)
        if simulation:
            assert len(cb) == 276
            background = np.setdiff1d(train, np.unique(pairs))
            sparse = np.random.default_rng(int(root.name.split('-')[1]) + 300000).choice(
                background, size=12, replace=False)
            folds = [('full', cb, background)]
            if not short:
                folds.append(('sparse', cb, np.sort(sparse)))
        else:
            group = blocks(g['tree'], train, len(data.in_scope))
            fold = np.sort(group[pairs], axis=1)
            folds = []
            for i, j in np.unique(fold, axis=0):
                if i >= 0:
                    keep = (group[train] >= 0) & ~np.isin(group[train], [i, j])
                    test = cb[(fold == [i, j]).all(axis=1)]
                    if thin:
                        for rep in range(8):
                            ids = np.random.default_rng(3000 + rep).permutation(train)
                            subset = ids[np.isin(ids, train[keep])][:12]
                            assert len(subset) == 12
                            folds.append((f'{i}-{j}-{rep}', test, np.sort(subset)))
                    else:
                        folds.append((f'{i}-{j}', test, train[keep]))
        rows = []
        for label, test, training in folds:
            ids = test[KEY].to_numpy()
            val = np.unique(ids)
            assert not np.intersect1d(training, val).size
            meta = dict(dataset=root.name, fold=label, branches=len(training))
            if simulation:
                meta.update(null_n=test.null_n.sum(), null_s=test.null_s.sum(), gen_n=test.gen_n.sum())
                rows.append(dict(**meta, method='CLI', **summarize(test, test.ECNany2spe.to_numpy())))
            eligible = data.eligible[training]
            ns, w0 = urn.fit_site_rates(data.ns_counts[training], eligible)
            fits = {'NS': (ns, w0, 0.)}
            fits.update({key: shrink(n[training], eligible, x) for key, x in predictors.items()})
            for method, (rate, w, beta) in fits.items():
                mass = data.ns_counts[training].sum() if method == 'NS' else n[training].sum()
                factor = coincidence_factor(rate, w, mass)
                pred, adjusted = predict(g, data, training, ids, rate, factor)
                site_p = rate * data.eligible[val]
                site_p /= np.maximum(site_p.sum(axis=1, keepdims=True), np.finfo(float).tiny)
                loss = -xlogy(n[val], site_p).sum()
                assert np.isfinite(loss)
                for suffix, prediction in [('', pred), ('_moment', adjusted)]:
                    rows.append(dict(**meta, method=method + suffix, w=w, beta=beta, n=n[val].sum(),
                                     site_loss=loss, **summarize(test, prediction)))
    print('Evaluated', root.name, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--simulated', action='store_true')
    options.add_argument('--thin', action='store_true')
    args = parser.parse_args()
    roots = sorted(p.parent for p in args.work.resolve().glob('*/truth.tsv')) if args.simulated else [
        args.work.resolve() / name for name in ['PGK', 'PEPC']]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for results in pool.map(evaluate, roots, [args.thin] * len(roots)) for r in results]
    pd.DataFrame(rows).to_csv(args.output, index=False, sep='\t', float_format='%.12g')


if __name__ == '__main__':
    main()
