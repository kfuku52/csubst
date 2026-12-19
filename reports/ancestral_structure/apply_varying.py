"""Test varying decay on held-out pairs and repeat the earlier controls in the new sample."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from fit_varying import (BASES, COMP, MODELS, NAMES, PANELS, SLOPES, SMOOTH, SMOOTH_SLOPES, coefficients, fingerprint,
                         fit, inputs, load_weights, partitions, sample, signature)
from bands import totals
from all_sites import calibrate, features
from coupling import allocation_gain
from evaluate_all_sites import CHECK, QUARTILES, dispersion
from position_controls import measure, verify
from predict_all_sites import METHODS, moved
from predict_shrinkage import weights_for
from scores import score
from slopes import LIMIT, fixed_sum

RULES = {'common': MODELS, 'local': MODELS, 'smooth': SMOOTH}
VARIABLE = [kind + '_' + model for kind, models in RULES.items() for model in models]
CONTACT = ['contact', 'matched', 'combined', 'capped', 'twice']
MAIN = ['none', 'global', *VARIABLE]
ADDITIONAL = [*METHODS, *CONTACT]


def version():
    paths = [Path(__file__), SLOPES, SMOOTH_SLOPES, COMP / 'all_weights.tsv', COMP / 'position_controls.py',
             COMP / 'predict_all_sites.py', COMP.parent / 'ancestral_enzymes' / 'slopes.py']
    return hashlib.sha256((signature() + fingerprint(paths)).encode()).hexdigest()


def contact_controls(y, b, maps, train, ids):
    """Use the same coverage and identical treatment of unsupported cells as the first study."""
    predictors = dict(contact=['contact'], matched=['global'], combined=['global', 'contact'],
                      twice=['global', 'global'])
    for method, keys in predictors.items():
        x = [maps[k][train] for k in keys]
        focal = [maps[k][ids] for k in keys]
        model = calibrate(y[train], b[train], x)
        yield method, b[ids] * model.factors(focal)
        if method == 'combined':
            capped = fixed_sum(y[train], b[train], x, LIMIT) if model.beta.sum() > LIMIT else model
            yield 'capped', b[ids] * capped.factors(focal)


def predict(cb, y, primary, parent, tv, valid, g, mapping, root, panel, *, repeat=False):
    gene = root.name
    omit = gene if panel in ['enzymes', 'taxa'] else 'none'
    shared = {'common': load_weights(omit), 'smooth': load_weights(omit, SMOOTH_SLOPES, smooth=True)}
    weights = weights_for(gene, panel)
    more = panel == 'validation' or repeat
    columns = MAIN + (ADDITIONAL if more else [])
    if more:
        maps = features(parent, cb[['branch_id_1', 'branch_id_2']].to_numpy(), pd.read_table(root / 'contacts.tsv'))
        for key in ['contact', 'global']:
            np.testing.assert_array_equal(maps[key] >= 0., maps['global'] >= 0.)
    folds, eligible, params = [], [], []
    profiles = {base: np.empty_like(y) for base in BASES}
    arrays = {}
    for label, b in primary.items():
        arrays[label] = b.sum(axis=1)
        for method in columns[1:]:
            key = label + ':' + method
            arrays[key] = np.full(len(cb), np.nan)
            arrays[key + ':allocation'] = np.zeros(len(cb))
    for job, train, fold in partitions(cb, tv, valid, mapping):
        ids = fold.ids
        folds.append(fold)
        eligible.append(valid[train].any(axis=0) & mapping[0])
        for label, b in primary.items():
            constant, bg, u, h = fit(y, b, g, fold.x, train)
            initial = b[ids]
            global_site = initial * constant.factors([g[ids]])
            profiles[label][ids] = global_site
            zero = bg.predict(np.zeros(len(NAMES)), initial, g[ids])
            np.testing.assert_allclose(zero, global_site, rtol=1.e-12, atol=1.e-14)
            by_method = {'global': global_site}
            for kind, models in RULES.items():
                for model in models:
                    theta = coefficients(u, h, model) if kind == 'local' else shared[kind][label][model]
                    key = kind + '_' + model
                    result = bg.predict(theta, initial, g[ids]) if bg.s else global_site
                    by_method[key] = result
                    site = bg.slopes(theta)
                    sd = np.sqrt(np.average((site - bg.s)**2, weights=bg.w)) if bg.w.sum() else 0.
                    params.append(dict(panel=panel, dataset=gene, baseline=label, model=key,
                                       fold_a=job[0], fold_b=job[1], training=train.sum(), testing=len(ids),
                                       slope=bg.s, sd=sd, **dict(zip(NAMES, theta, strict=True))))
            if more:
                by_method.update(contact_controls(y, b, maps, train, ids))
                for name, values, matrix in moved(global_site, fold, weights[label]):
                    key = label + ':' + name
                    arrays[key][ids] = values
                    profile = global_site if matrix is None else matrix
                    arrays[key + ':allocation'][ids] = allocation_gain(y[ids], initial, profile)
            for method, result in by_method.items():
                key = label + ':' + method
                arrays[key][ids] = result.sum(axis=1)
                arrays[key + ':allocation'][ids] = allocation_gain(y[ids], initial, result)
    np.testing.assert_array_equal(np.sort(np.concatenate([f.ids for f in folds])), np.arange(len(y)))
    band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
    frame = pd.concat([cb.drop(columns=['codon']), pd.DataFrame(arrays)], axis=1)
    rows = []
    for label in BASES:
        for model in columns:
            row = score(frame, band, label, model)
            rows.append(dict(dataset=gene, panel=panel, **row, joint_gain=row['count_gain'] + row['allocation_gain']))
    table = pd.DataFrame(rows)
    q = table[QUARTILES].to_numpy()
    logq = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    table['profile_rms'] = dispersion(logq)[:, 0]
    audit = {}
    if more:
        audit = measure(panel, gene, cb, y, primary, profiles, folds, eligible, weights)
        verify(audit, table)
    return table, pd.DataFrame(params), pd.DataFrame(totals(cb, panel, gene)), audit


def check_profiles(table, previous):
    keys = ['dataset', 'baseline', 'model']
    old, new = [frame.set_index(keys) for frame in (previous, table)]
    models = table.model.unique()
    shared = set(models) & set(previous.model)
    if not {'none', 'global'}.issubset(shared):
        raise ValueError('Missing reference methods.')
    selection = new.loc[new.index.get_level_values('model').isin(shared), CHECK].sort_index()
    pd.testing.assert_frame_equal(old.loc[selection.index, CHECK], selection,
                                  check_exact=False, rtol=1.e-9, atol=1.e-12)


def run(args):
    genes, coords = sample(args.panel)
    if args.gene:
        if not set(args.gene).issubset(genes):
            raise ValueError('Unknown gene for this panel.')
        genes = sorted(set(args.gene))
    out, source = args.out.resolve(), args.fits.resolve()
    out.mkdir(exist_ok=args.resume)
    token = version() + '\n' + args.panel + '\n' + str(args.repeat) + '\n'
    marker = out / 'run.txt'
    if not args.resume:
        marker.write_text(token)
    if marker.read_text() != token:
        raise ValueError('Changed weights, panel or procedure.')
    if args.panel != 'validation':
        previous = pd.read_table(COMP / 'shrink_genes.tsv')
        previous = previous[previous.panel == args.panel]
    for gene in genes:
        root = source / gene
        path = out / (gene + '.tsv')
        if not path.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), path.with_suffix('.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                table, params, bands, audit = predict(*inputs(root, coords), root, args.panel, repeat=args.repeat)
                if audit:
                    name = gene + '.npz'
                    np.savez_compressed(Path(tmp) / name, **audit, panel=args.panel, gene=gene, version=version())
                    (Path(tmp) / name).replace(out / name)
                for data, suffix in [(params, '.parameters.tsv'), (bands, '.bands.tsv'), (table, '.tsv')]:
                    target = Path(tmp) / (gene + suffix)
                    data.to_csv(target, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                    target.replace(out / target.name)
        table = pd.read_table(path)
        if args.panel != 'validation':
            check_profiles(table, previous[previous.dataset == gene])
        print(args.panel, gene, len(table), 'estimates ready', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=PANELS)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--gene', nargs='+')
    cli.add_argument('--repeat', action='store_true', help='Repeat the controls on earlier panels too.')
    run(cli.parse_args())
