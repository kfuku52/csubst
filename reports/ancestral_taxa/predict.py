"""Predict on clade holdouts in disjoint taxon sets, transferring only a site average."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_sidechain'))
from signed import oriented, residuals
from smooth import coordinates
from transfer import adjusted, parent_distance
from holdouts import KEY, projections
from precision import BASES, STANDARD, agreement, components, features, predict, raw, summarize
from slopes import trial
from scores import score

HERE = Path(__file__).resolve().parent
PANELS = ['mammals', 'other']
MODELS = [*STANDARD, 'decay_sequence', 'decay_shuffle']
FIXED = {'raw': -4., 'swap': -4., 'background': -4., 'background_swap': -4.,
         'centered': 1., 'centered_swap': 1.}


def site_average(z, mask):
    count = mask.sum(axis=0)
    return np.divide(np.where(mask, z, 0.).sum(axis=0), count, out=np.zeros(z.shape[1]), where=count > 0)


def site_models(cb, root, label_profiles, obs, info, previous=None, *, registry=None):
    if registry is None:
        registry = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv').set_index('gene')
    xyz = coordinates(root, registry, obs.shape[1])
    tv, valid = parent_distance(info.aa_parent[info.aa_rows], cb[KEY].to_numpy())
    mask = np.zeros_like(valid)
    group = cb[['fold_a', 'fold_b']].to_numpy()
    effect, _ = oriented(tv, valid, xyz, group, residuals(label_profiles, obs), support=mask)
    frozen = {k: site_average(effect[k], mask) for k in ('raw', 'swap')}
    settings = FIXED.copy()
    if previous is not None:
        for k in ['raw', 'swap']:
            name = 'from_mammals' if k == 'raw' else 'from_mammals_swap'
            effect[name] = previous[k][None, :] * mask
            settings[name] = -4.
    rows = []
    band = np.searchsorted(cb.dist_bl.quantile([.25, .50, .75]).to_numpy(), cb.dist_bl)
    for label, profile in label_profiles.items():
        frame = cb.copy()
        frame[label] = profile.sum(axis=1)
        for kind, gamma in [('none', 0.), *settings.items()]:
            if kind != 'none':
                key = label + ':' + kind
                frame[key], frame[key + ':allocation'] = adjusted(profile, obs, effect[kind], gamma)
            stats = score(frame, band, label, kind)
            np.testing.assert_allclose(stats['expected_n'], profile.sum(), rtol=1.e-12)
            rows.append(dict(dataset=root.name, subset='sites', gamma=gamma, **stats))
    return rows, frozen


def estimate(root, source=None, previous=None, *, registry=None):
    if source is None:
        # An independent pass recreates the branch folds and checks the
        # projection totals against both archived searches.
        with TemporaryDirectory() as tmp, chdir(tmp):
            source = projections(root)[0]
    frame, y, codon, empirical, info, diagnostics = raw(root, source)
    pairs = frame[KEY].to_numpy()
    x = features(info.aa_parent[info.aa_rows], pairs, pd.read_table(root / 'contacts.tsv'))
    maps = agreement(x)
    use = ~frame.sister.to_numpy()
    regular, fitted, predictions = [], [], {}
    for label, u in zip(BASES, [codon, empirical], strict=True):
        base, gap = components(u, pairs)
        frame[label] = base.sum(axis=1)
        for subset in ['non_sister', 'at_least_one']:
            allowed = use if subset == 'non_sister' else use & frame.adequate.to_numpy()
            added = predict(frame, allowed, label, base, gap, y, maps, x, weights=[])
            values = pd.concat([frame[allowed], added], axis=1, verify_integrity=True)
            regular.extend(summarize(values, label, MODELS, root.name, subset))
            if subset == 'non_sister':
                sites = np.full_like(y, np.nan)
                extra = trial(frame, use, base, y, x, label, fitted, global_sites=sites)
                predictions[label] = sites[use]
                for alias, old in [('global', 'decay_global'), ('free_contact', 'decay_global+contact')]:
                    np.testing.assert_allclose(extra[label + ':' + alias], added[label + ':' + old],
                                               rtol=1.e-9, atol=1.e-12)
                np.testing.assert_allclose(predictions[label].sum(axis=1), added[label + ':decay_global'],
                                           rtol=1.e-9, atol=1.e-12)
                comparison = pd.concat([frame[use], extra], axis=1, verify_integrity=True)
                names = [k.split(':')[1] for k in extra if k.count(':') == 1]
                regular.extend(summarize(comparison, label, names, root.name, 'slopes'))
    local, frozen = site_models(frame[use].reset_index(drop=True), root, predictions, y[use], info, previous,
                                registry=registry)
    return pd.DataFrame([*regular, *local]), frozen, diagnostics


def verify(first, direct, signed):
    # Verify unrounded mammalian controls and the earlier signed curves.
    keys = ['baseline', 'subset', 'model']
    recorded = pd.read_table(direct)
    table = recorded[recorded.subset != 'all'].set_index(keys)
    common = ['pairs', 'expected_n', 'q1', 'q2', 'q3', 'q4', 'count_gain', 'allocation_gain', 'odds_gain']
    np.testing.assert_allclose(first.set_index(keys).loc[table.index, common], table[common],
                               rtol=1.e-9, atol=1.e-12, equal_nan=True)
    curves = pd.read_table(signed)
    check = curves[curves.subset == 'all'].set_index(['baseline', 'term', 'gamma'])
    for _, row in first[first.subset == 'sites'].iterrows():
        target = check.loc[(row.baseline, 'raw' if row.model == 'none' else row.model, row.gamma)]
        columns = common[:-1]
        np.testing.assert_allclose(row[columns].to_numpy(float), target[columns].to_numpy(float),
                                   rtol=1.e-9, atol=1.e-12, equal_nan=True)


def run(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume or args.available)
    genes = pd.read_table(HERE / 'manifest.tsv')
    genes = list(genes[genes.status == 'included'].gene)
    results, audits = [], []
    for gene in genes:
        record = out / (gene + '.tsv')
        audit = out / (gene + '.audit.tsv')
        roots = [d.resolve() / gene for d in (args.mammals, args.other)]
        if args.available and not (roots[1] / 'complete').is_file():
            continue
        if not record.exists():
            if (roots[0] / 'contacts.tsv').read_bytes() != (roots[1] / 'contacts.tsv').read_bytes():
                raise ValueError('Contact tables must be identical.')
            columns = [*KEY, 'dist_bl', 'terminal', 'fold_a', 'fold_b', 'OCNany2spe', 'OCSany2spe',
                       'ECNany2spe', 'ECSany2spe', 'codon', 'codon_ECS']
            old = pd.read_table(args.predictions / gene / 'heldout.tsv.gz', usecols=columns)
            direct = args.precision.resolve() / record.name
            signed = args.signed.resolve() / record.name
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                first, frozen, ma = estimate(roots[0], source=old)
                verify(first, direct, signed)
                with TemporaryDirectory(dir=tmp) as other, chdir(other):
                    second, _, oa = estimate(roots[1], previous=frozen)
                table = pd.concat([df.assign(panel=p) for df, p in zip([first, second], PANELS, strict=True)])
                checks = pd.DataFrame([dict(dataset=gene, panel=p, **row)
                                       for row, p in zip([ma, oa], PANELS, strict=True)])
                checks.to_csv(audit, sep='\t', index=False, float_format='%.17g')
                part = Path(tmp) / record.name
                table.to_csv(part, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                part.replace(record)
        data = pd.read_table(record)
        if set(data.dataset) != {gene} or set(data.panel) != set(PANELS):
            raise ValueError(f'Unexpected dataset selection for {record}')
        results.append(data)
        audits.append(pd.read_table(audit))
        print(gene, 'both taxon groups and mammalian controls verified.', flush=True)
    if len(results) == len(genes):
        for name, frames in [('genes', results), ('diagnostics', audits)]:
            pd.concat(frames).to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.17g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['mammals', 'predictions', 'precision', 'signed', 'other', 'out']:
        parser.add_argument(key, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    run(parser.parse_args())
