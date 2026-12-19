"""Test models trained on other proteins on their disjoint nonmammalian relatives."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ancestral_taxa'))
from predict import estimate

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ancestral_composition'))
from all_sites import KEY, prepare
from compose import BASES, COLUMNS, HERE as COMPOSITION, data
from fit_all_sites import load_weights
from predict_all_sites import DIRECTIONS, METHODS, evaluate
from predict_composition import selections
from evaluate_all_sites import CHECK, QUARTILES, TESTS, contrast, dispersion
from apply_pairs import frozen_pairs

HERE = Path(__file__).resolve().parent
ORIGINAL = {'non_sister': {'decay_contact': 'contact', 'decay_global+contact': 'combined'},
            'slopes': {'common_contact': 'capped', 'twice': 'twice', 'common_sequence': 'capped_sequence',
                       'common_shuffle': 'capped_shuffle'}}
TEST = [*TESTS, ('contact', 'none'), ('combined', 'matched'), ('twice', 'matched'), ('capped', 'matched'),
        ('capped', 'capped_sequence'), ('capped', 'capped_shuffle')]
for kind in ['site', 'pair']:
    key = 'matched_' + kind + '_'
    TEST.extend((key + 'VAP', control) for control in ['matched', key + 'VA', key + 'VAS'])


def parameters():
    site = pd.read_table(COMPOSITION / 'weights.tsv', converters={k: float for k in COLUMNS})
    direct = frozen_pairs()
    weights = {}
    for label in BASES:
        existing = dict(selections(site, 'replication', None, label))
        weights[label] = {'site_' + name: existing[name][:4] for name in DIRECTIONS}
        weights[label].update({'pair_' + key: value for key, value in direct[label].items()})
    return weights


def compare_one(root, registry):
    # Each independent projection needs a fresh CSUBST output directory.
    with TemporaryDirectory() as tmp, chdir(tmp):
        earlier, _, _ = estimate(root, registry=registry)
    with TemporaryDirectory() as tmp, chdir(tmp):
        cb, y, primary, profiles, folds, matched = prepare(root, registry, matched=True)
    with TemporaryDirectory() as tmp, chdir(tmp):
        old_cb, old_y, previous, previous_folds = data(root, registry)
    np.testing.assert_array_equal(cb[KEY + ['fold_a', 'fold_b']], old_cb[KEY + ['fold_a', 'fold_b']])
    np.testing.assert_array_equal(old_y, y)
    for label in BASES:
        np.testing.assert_allclose(matched[label], previous[label], rtol=1.e-10, atol=1.e-13)
    full = load_weights(COMPOSITION / 'all_weights.tsv')
    rows = pd.DataFrame(evaluate(root.name, 'outside', full, cb, y, primary, profiles, folds, matched))
    restricted = pd.DataFrame(evaluate(root.name, 'outside', parameters(), cb, y, primary, previous,
                                       previous_folds, matched))
    for key, origin in [('none', 'none'), ('matched', 'decay_global')]:
        current = rows[rows.model == key].set_index('baseline').loc[list(BASES)]
        old = earlier[(earlier.subset == 'non_sister') & (earlier.model == origin)].set_index('baseline').loc[list(BASES)]
        np.testing.assert_allclose(current[CHECK], old[CHECK], rtol=1.e-9, atol=1.e-12, equal_nan=True)
    subset = restricted[restricted.model.isin(METHODS)].copy()
    subset['model'] = 'matched_' + subset.model
    pieces = [rows, subset]
    for category, labels in ORIGINAL.items():
        chosen = earlier[(earlier.subset == category) & earlier.model.isin(labels)].copy()
        chosen['model'] = chosen.model.map(labels)
        chosen['joint_gain'] = chosen.count_gain + chosen.allocation_gain
        pieces.append(chosen)
    combined = pd.concat(pieces, ignore_index=True)
    out = combined[['dataset', 'baseline', 'model', *CHECK, 'joint_gain']].copy()
    qs = out[QUARTILES].to_numpy()
    logs = np.log(qs, out=np.full_like(qs, np.nan), where=qs > 0.)
    out['profile_rms'] = dispersion(logs)[:, 0]
    np.testing.assert_allclose(out.profile_rms, logs.std(axis=1), atol=1.e-13, equal_nan=True)
    return out


def run(args):
    fits = args.fits.resolve()
    out = args.out.resolve()
    out.mkdir()
    fixed = pd.read_table(HERE.parent / 'manifest.tsv').set_index('gene')
    sample = pd.read_table(HERE / 'manifest.tsv')
    genes = sorted(sample.loc[sample.status == 'included', 'gene'])
    quality = pd.read_table(fits / 'quality.tsv').set_index('gene').sort_index()
    if quality.index.tolist() != genes:
        raise ValueError('Invalid fit diagnostics.')
    tables = []
    for gene in genes:
        root = fits / gene
        if (root / 'complete').read_text() != f'ECMK07+F+R4\t{447101 + fixed.index.get_loc(gene)}\n':
            raise ValueError(f'Unexpected fit for {gene}.')
        with (out / (gene + '.log')).open('w') as log, redirect_stdout(log), redirect_stderr(log):
            table = compare_one(root, fixed)
        tables.append(table)
        print(gene, 'verified', table.pairs.iloc[0], 'pairs', flush=True)
    frame = pd.concat(tables)
    required = ['none', 'global', 'matched', *METHODS, *['matched_' + k for k in METHODS],
                *[k for terms in ORIGINAL.values() for k in terms.values()]]
    keys = ['dataset', 'baseline', 'model']
    expected = pd.MultiIndex.from_product([genes, BASES, required])
    if frame.duplicated(keys).any() or set(frame.set_index(keys).index) != set(expected):
        raise ValueError('Unexpected comparison set.')
    for _, group in frame.groupby(keys[:2]):
        for col in ['observed_n', 'observed_s', 'expected_s', 'pairs']:
            np.testing.assert_allclose(group[col], group[col].iloc[0], rtol=1.e-12)
        for key, variants in [('global', METHODS), ('matched', ['matched_' + k for k in METHODS])]:
            block = group[group.model.isin([key, *variants])]
            np.testing.assert_allclose(block.expected_n, block.expected_n.iloc[0], rtol=1.e-12)
    results = dict(genes=frame, contrasts=pd.DataFrame(contrast(frame, genes, TEST)))
    keep = quality.index[quality[['nonfinite', 'warning_lines']].eq(0).all(axis=1)].tolist()
    if keep and len(keep) != len(genes):
        results['sensitivity'] = pd.DataFrame(contrast(frame[frame.dataset.isin(keep)], keep, TEST))
    for name, table in results.items():
        table.to_csv(out / (name + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(name, len(table), 'rows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fits', type=Path)
    cli.add_argument('out', type=Path)
    run(cli.parse_args())
