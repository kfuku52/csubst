"""Pair the ordinary CSUBST count estimators on the same held-out clades, with and without sisters."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import empirical_urn as urn
from holdouts import KEY, features, projections
from scores import paired, score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_coupling'))
from coupling import agreement, components
from estimate import adjust
from prepare import urn_profiles

BASES = ('codon', 'empirical_all')
CONTRASTS = [('decay_contact', 'none'), ('decay_global', 'none'), ('decay_global+contact', 'decay_global'),
             ('decay_contact', 'decay_global'), ('decay_contact', 'decay_sequence'),
             ('decay_contact', 'decay_shuffle'), ('bounded_contact', 'none'), ('bounded_global', 'none'),
             ('bounded_contact', 'bounded_constant'), ('bounded_contact', 'bounded_global'),
             ('bounded_contact', 'bounded_sequence'), ('bounded_contact', 'bounded_shuffle')]


def odds_comparisons():
    for kind in ['bounded', 'decay']:
        prefix = 'odds_' + kind + '_'
        for name in ['global', 'contact']:
            yield prefix + name, 'none'
            yield prefix + name, kind + '_' + name
        for control in ['global', 'global+sequence', 'global+shuffle']:
            yield prefix + 'global+contact', prefix + control


def sisters(pairs, parents):
    return parents[pairs[:, 0]] == parents[pairs[:, 1]]


def verify_cli(root, cli, parents):
    """Compare all pairs before restricting to the clades with defined folds."""
    cb = pd.read_table(root / 'counts.tsv').sort_values(KEY)
    cb = cb.loc[~sisters(cb[KEY].to_numpy(), parents)]
    common = ['dist_bl', 'OCNany2spe', 'OCSany2spe']
    estimates = ['ECNany2spe', 'ECSany2spe']
    for name, columns in [('urn', estimates), ('codon_model', ['codon', 'codon_ECS'])]:
        ref = pd.read_table(cli / name / 'csubst_cb_2.tsv').sort_values(KEY)
        np.testing.assert_array_equal(ref[KEY], cb[KEY])
        np.testing.assert_allclose(ref[common + estimates], cb[common + columns], rtol=1.e-9, atol=1.e-12)


def verify_inclusive(data, previous, coupled):
    """The two analyses have independent implementations of each adjustment."""
    for kind, path in [('decay', previous / 'heldout.tsv.gz'), ('bounded', coupled / 'regular.tsv.gz')]:
        ref = pd.read_table(path)
        np.testing.assert_array_equal(ref[KEY], data[KEY])
        for name in data:
            if name.startswith('codon:' + kind + '_'):
                column = name.replace(':' + kind + '_', ':')
                np.testing.assert_allclose(data[name], ref[column], rtol=1.e-9, atol=1.e-12)


def predict(cb, allowed, label, base, gap, y, maps, x, *, weights=None):
    """Fit all five bounded maps and five decays on each clade complement."""
    group = cb[['fold_a', 'fold_b']].to_numpy()
    pairs = cb[KEY].to_numpy()
    syn = cb['codon_ECS' if label == 'codon' else 'ECSany2spe'].to_numpy()
    rows = []
    for job in np.unique(group[allowed], axis=0):
        train = ~np.isin(group, job).any(axis=1) & allowed
        test = (group == job).all(axis=1) & allowed
        if not train.any() or not test.any() or np.isin(pairs[train], pairs[test]).any():
            raise ValueError(f'Invalid clade partition {job}')
        mask = train | test
        gain = {}
        values, fits = adjust(label, base[mask], gap[mask], y[mask], cb.OCSany2spe.to_numpy()[mask], syn[mask],
                              {k: v[mask] for k, v in maps.items()}, {k: v[mask] for k, v in x.items()},
                              test[mask], allocation=gain, profile_odds=weights is not None)
        if weights is not None:
            weights.extend(dict(fold_a=job[0], fold_b=job[1], **fit)
                           for fit in fits if fit['model'].startswith('odds_'))
        result = {}
        for key in gain:
            name = label + ':' + (key if key.startswith(('decay_', 'odds_')) else 'bounded_' + key)
            result[name] = values[key]
            result[name + ':allocation'] = gain[key]
        rows.append(pd.DataFrame(result, index=np.flatnonzero(test)))
    predictions = pd.concat(rows, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(predictions.index, cb.index[allowed])
    return predictions


def estimate(root, previous, coupled, cli=None, *, weights=None):
    cb, y, codon, g, data, _, _ = projections(root, by_destination=True)
    if cli is not None:
        verify_cli(root, cli, data.parents)
    if cb.duplicated(KEY).any():
        raise ValueError('Duplicate branch pairs')
    pairs = cb[KEY].to_numpy()
    include = {'all': np.ones(len(cb), dtype=bool), 'non_sister': ~sisters(pairs, data.parents)}
    x = features(data.aa_parent[data.aa_rows], pairs, pd.read_table(root / 'contacts.tsv'))
    maps = agreement(x)
    training = g['_asrv_training_ids']
    rate = urn._fit(data, training).n_rate
    empirical = urn_profiles(g, data, training, rate)
    results = {k: [] for k in include}
    for label, u, column in [('codon', codon, 'codon'), ('empirical_all', empirical, 'ECNany2spe')]:
        base, gap = components(u, pairs)
        expected = base.sum(axis=1)
        np.testing.assert_allclose(expected, cb[column], rtol=1.e-9, atol=1.e-12)
        cb[label] = expected
        for key, allowed in include.items():
            fitted = [] if weights is not None else None
            results[key].append(predict(cb, allowed, label, base, gap, y, maps, x, weights=fitted))
            if weights is not None:
                weights.extend(dict(dataset=root.name, subset=key, **row) for row in fitted)
    scored = []
    for name, allowed in include.items():
        frame = pd.concat([cb[allowed], *results[name]], axis=1, verify_integrity=True)
        if name == 'all':
            verify_inclusive(frame, previous, coupled)
        terminal = 'terminal' if name == 'all' else 'terminal_non_sister'
        for subset, batch in [(name, frame), (terminal, frame[frame.terminal])]:
            band = np.searchsorted(batch.dist_bl.quantile([.25, .5, .75]).to_numpy(), batch.dist_bl)
            for label in BASES:
                models = [k.split(':')[1] for k in batch if k.startswith(label + ':') and k.count(':') == 1]
                if len(models) != (10 if weights is None else 20):
                    raise ValueError('Incomplete adjustment panel')
                for model in ['none', *models]:
                    scored.append(dict(dataset=root.name, subset=subset, **score(batch, band, label, model)))
    return pd.DataFrame(scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('coupled', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--profile-odds', action='store_true', help='Also fit background N/S weights.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--controls', type=Path, help='Use development data and verify against these CLI outputs.')
    mode.add_argument('--available', action='store_true', help='Evaluate only currently completed genes.')
    mode.add_argument('--resume', action='store_true', help='Finish an incomplete panel with the same inputs.')
    args = parser.parse_args()
    panel = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    names = ['PEPC', 'PGK'] if args.controls else list(panel[panel.status == 'included'].gene)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.available or args.resume)
    frames, diagnostics = [], []
    expected_rows = 168 if args.profile_odds else 88
    for name in names:
        root = args.fits.resolve() / name
        previous = args.previous.resolve() / (name + '-pred' if args.controls else name)
        coupled = args.coupled.resolve() / name
        cli = args.controls.resolve() / name if args.controls else None
        dest = out / (name + '.tsv')
        slopes = out / (name + '.weights.tsv')
        if not dest.exists():
            if args.available and not (coupled / 'coefficients.tsv').is_file():
                continue
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (name + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                weights = [] if args.profile_odds else None
                result = estimate(root, previous, coupled, cli, weights=weights)
                if weights is not None:
                    pd.DataFrame(weights).to_csv(slopes, sep='\t', index=False, na_rep='NA')
                partial = Path(tmp) / dest.name
                result.to_csv(partial, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                partial.replace(dest)
            print(name, 'verified', flush=True)
        frame = pd.read_table(dest)
        if not (frame.dataset == name).all() or len(frame) != expected_rows:
            raise ValueError(f'Unexpected gene scores in {dest}')
        if args.profile_odds:
            diagnostics.append(pd.read_table(slopes))
        frames.append(frame)
    if len(frames) == len(names):
        data = pd.concat(frames, ignore_index=True)
        if data.duplicated(['dataset', 'subset', 'baseline', 'model']).any():
            raise ValueError('Incomplete or duplicated gene scores')
        odds = data.model.str.startswith('odds_')
        regular = data[~odds]
        tables = {'genes': regular, 'contrasts': pd.DataFrame(paired(regular, contrasts=CONTRASTS, baselines=BASES))}
        if args.profile_odds:
            tables['odds_genes'] = data[odds]
            contrasts = pd.DataFrame(paired(data, contrasts=list(odds_comparisons()), baselines=BASES))
            tables['odds_contrasts'] = contrasts[contrasts.metric != 'allocation_gain']
            keys = ['dataset', 'subset', 'baseline', 'model']
            by_model = pd.concat(diagnostics).groupby(keys)
            stats = by_model.coefficient.agg(['size', 'mean', 'median'])
            tables['odds_weights'] = stats.join(by_model.status.value_counts().unstack(fill_value=0)).reset_index()
        for filename, table in tables.items():
            table.to_csv(out / (filename + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    main()
