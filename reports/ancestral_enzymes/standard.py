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


def predict(cb, allowed, label, base, gap, y, maps, x):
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
        values, _ = adjust(label, base[mask], gap[mask], y[mask], cb.OCSany2spe.to_numpy()[mask], syn[mask],
                           {k: v[mask] for k, v in maps.items()}, {k: v[mask] for k, v in x.items()},
                           test[mask], allocation=gain)
        result = {}
        for key in gain:
            name = label + ':' + (key if key.startswith('decay_') else 'bounded_' + key)
            result[name] = values[key]
            result[name + ':allocation'] = gain[key]
        rows.append(pd.DataFrame(result, index=np.flatnonzero(test)))
    predictions = pd.concat(rows, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(predictions.index, cb.index[allowed])
    return predictions


def estimate(root, previous, coupled, cli=None):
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
            results[key].append(predict(cb, allowed, label, base, gap, y, maps, x))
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
                if len(models) != 10:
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--controls', type=Path, help='Use development data and verify against these CLI outputs.')
    mode.add_argument('--available', action='store_true', help='Evaluate only currently completed genes.')
    mode.add_argument('--resume', action='store_true', help='Finish an incomplete panel with the same inputs.')
    args = parser.parse_args()
    panel = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    names = ['PEPC', 'PGK'] if args.controls else list(panel[panel.status == 'included'].gene)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.available or args.resume)
    frames = []
    for name in names:
        root = args.fits.resolve() / name
        previous = args.previous.resolve() / (name + '-pred' if args.controls else name)
        coupled = args.coupled.resolve() / name
        cli = args.controls.resolve() / name if args.controls else None
        dest = out / (name + '.tsv')
        if not dest.exists():
            if args.available and not (coupled / 'coefficients.tsv').is_file():
                continue
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (name + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                result = estimate(root, previous, coupled, cli)
                partial = Path(tmp) / dest.name
                result.to_csv(partial, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                partial.replace(dest)
            print(name, 'verified', flush=True)
        frame = pd.read_table(dest)
        if not (frame.dataset == name).all() or len(frame) != 88:
            raise ValueError(f'Unexpected gene scores in {dest}')
        frames.append(frame)
    if len(frames) == len(names):
        data = pd.concat(frames, ignore_index=True)
        if data.duplicated(['dataset', 'subset', 'baseline', 'model']).any() or len(data) != len(names) * 88:
            raise ValueError('Incomplete or duplicated gene scores')
        summary = pd.DataFrame(paired(data, contrasts=CONTRASTS, baselines=BASES))
        for filename, table in [('genes', data), ('contrasts', summary)]:
            table.to_csv(out / (filename + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')


if __name__ == '__main__':
    main()
