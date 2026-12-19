"""Compare parent-distance trends in real data using matched structure-prior fits."""
import argparse
from contextlib import chdir, redirect_stdout
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import epistasis, ete
from evaluate import HERE, KEY, arguments, blocks, load
from prior import coincidence_factor, packing_feature, predict, shrink


def search(root):
    root.mkdir()
    name = root.name
    source = HERE.parents[1] / 'csubst/dataset'
    for f in [*source.glob(name + '.alignment.fa*'), source / (name + '.tree.nwk')]:
        shutil.copyfile(f, root / f.name)
    args = arguments(root / f'{name}.alignment.fa', root / f'{name}.tree.nwk',
                     root / f'{name}.alignment.fa.iqtree')
    for model in ('urn', 'codon_model'):
        opts = args.copy()
        if model == 'codon_model':
            opts[opts.index('urn')] = model
            i = opts.index('--asrv')
            del opts[i:i + 2]
        with (root / (model + '.log')).open('w') as out:
            subprocess.run([sys.executable, '-m', 'csubst', *opts, '--outdir', model], cwd=root,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        assert json.loads((root / model / 'csubst_search_run.json').read_text())['status'] == 'complete'
    return args


def predictions(g, data, n, features, training, pairs):
    eligible = data.eligible[training]
    targets = {'N': np.zeros(len(features)), 'degree': packing_feature(features.degree),
               'WCN': packing_feature(features.wcn), 'shuffle': packing_feature(features.wcn, True)}
    for label, counts in [('N', n[training]), ('NS', data.ns_counts[training])]:
        for key, x in targets.items():
            if label == 'NS' and key == 'shuffle':
                continue
            method = label if key == 'N' else (key if label == 'N' else label + '_' + key)
            rate, w, _ = shrink(counts, eligible, x)
            factor = coincidence_factor(rate, w, counts.sum())
            base, second = predict(g, data, training, pairs, rate, factor)
            yield method, base
            if label == 'N' or key == 'N':
                yield method + '_moment', second


def fit(root, args):
    name = root.name
    cb, codon = [pd.read_table(root / model / 'csubst_cb_2.tsv').sort_values(KEY).reset_index(drop=True)
                 for model in ('urn', 'codon_model')]
    np.testing.assert_array_equal(cb[KEY], codon[KEY])
    same = ['dist_bl', 'OCNany2spe', 'OCSany2spe']
    np.testing.assert_allclose(cb[same], codon[same], rtol=1e-10, atol=1e-13)
    np.testing.assert_array_equal(cb.dist_bl, cb.dist_parent_bl)
    g, data, pooled, n = load(args)
    train = g['_asrv_training_ids']
    features = pd.read_table(HERE / f'{name}.tsv')
    np.testing.assert_array_equal(features.site, np.arange(1, n.shape[1] + 1))
    fold = blocks(g['tree'], train, len(n))
    # Retrieve the same monophyletic subtrees before grouping them into folds.
    k = np.count_nonzero((fold >= 0) & (fold[data.parents] < 0))
    _, subtree, _ = epistasis.tree_layout(g['tree'], len(n), target_clades=k)
    terminal = np.zeros(len(n), dtype=bool)
    for node in ete.iter_leaves(g['tree']):
        terminal[int(ete.get_prop(node, 'numerical_label'))] = True
    pairs = cb[KEY].to_numpy()
    ok = np.isin(pairs, train).all(axis=1) & (fold[pairs] >= 0).all(axis=1)
    np.testing.assert_array_equal((subtree[train] < 0), (fold[train] < 0))
    ids = pairs[ok]
    out = cb.loc[ok, KEY + same].copy().reset_index(drop=True)
    out['terminal'] = terminal[ids].all(axis=1)
    out[['subtree_a', 'subtree_b']] = subtree[ids]
    out['ECS'] = cb.ECSany2spe.to_numpy()[ok]
    out['codon_ECS'] = codon.ECSany2spe.to_numpy()[ok]
    out['codon'] = codon.ECNany2spe.to_numpy()[ok]
    out['CLI'] = cb.ECNany2spe.to_numpy()[ok]
    np.testing.assert_allclose(predict(g, data, train, ids, pooled.n_rate), out.CLI, rtol=1e-9, atol=1e-12)
    base = out.copy()
    for method, values in predictions(g, data, n, features, train, ids):
        if method == 'NS':
            np.testing.assert_allclose(values, out.CLI, rtol=1e-9, atol=1e-12)
        else:
            out['pooled_' + method] = values
    groups = np.sort(fold[ids], axis=1)
    ref = pd.read_table(HERE / 'real.tsv')
    for rep in ['all', *map(str, range(8))]:
        if rep != 'all':
            out = base.copy()
            order = np.random.default_rng(3000 + int(rep)).permutation(train)
        for i, j in np.unique(groups, axis=0):
            sel = (groups == [i, j]).all(axis=1)
            background = train[(fold[train] >= 0) & ~np.isin(fold[train], [i, j])]
            if rep != 'all':
                background = np.sort(order[np.isin(order, background)][:12])
                assert len(background) == 12
            assert not np.intersect1d(ids[sel], background).size
            for method, values in predictions(g, data, n, features, background, ids[sel]):
                out.loc[sel, method] = values
        # Match the original study's counts and pooled omega in every repeat.
        rows = ref[(ref.dataset == name) & (ref.repeat == rep)]
        assert len(rows) == 10
        for row in rows.itertuples():
            assert len(out) == row.pairs
            obs, exp = out.OCNany2spe.sum(), out[row.method].sum()
            omega = obs / exp * out.ECS.sum() / out.OCSany2spe.sum()
            np.testing.assert_allclose([obs, exp, omega], [row.ocn, row.ecn, row.omega], rtol=1e-9)
        assert np.isfinite(out.to_numpy(dtype=float)).all() and not out.duplicated(KEY).any()
        yield rep, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work.resolve()
    for name in ['PGK', 'PEPC']:
        root = work / name
        args = search(root)
        with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'fit.log').open('w') as log, redirect_stdout(log):
            for rep, pairs in fit(root, args):
                pairs.to_csv(work / f'{name}-{rep}.tsv', sep='\t', index=False)
        print(name, len(pairs), flush=True)


if __name__ == '__main__':
    main()
