"""Rebuild held-out branch-pair predictions and verify their aggregate scores before trend analysis."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from apply_varying import calibrate, contact_controls, features, inputs, moved, partitions, version, weights_for
from fit_varying import BASES, HERE, KEY, fingerprint, sample
from margin_inputs import COLUMNS
from scores import score
from summary_tables import BANDS, COMMON, FULL, MATCHED, PANELS, aligned, sources

SUPPLEMENT = 'validation_outside'
COHORTS = [*PANELS, SUPPLEMENT]
MODELS = [*MATCHED, 'all_global', *FULL]
CHECK = [*COMMON, 'expected_n', *BANDS, 'abs_log_ratio', 'count_gain', 'odds_gain']


def reference(panel):
    if panel == SUPPLEMENT:
        directory = HERE / 'validation/nonmammals'
        records = pd.read_table(directory / 'varying_genes.tsv')
        bands = pd.read_table(directory / 'varying_bands.tsv')
        table = aligned(panel, records, records, bands)
    else:
        table, bands = sources([panel])
    return table, bands


def signature():
    source = fingerprint([Path(__file__), HERE / 'summary_tables.py'])
    return hashlib.sha256((source + version()).encode()).hexdigest()


def rebuild(root, panel, coords):
    cb, y, primary, parent, tv, valid, g, mapping = inputs(root, coords)
    pairs = cb[KEY].to_numpy()
    weights = weights_for(root.name, panel)
    maps = features(parent, pairs, pd.read_table(root / 'contacts.tsv'))
    keep = maps['global'] >= 0.
    np.testing.assert_array_equal(keep, maps['contact'] >= 0.)
    np.testing.assert_array_equal(maps['global'][keep], g[keep])
    data = {key: cb[key].to_numpy() for key in COLUMNS}
    data['pairs'] = pairs
    group = np.full(len(cb), -1, dtype=int)
    totals = {key: {k: np.full(len(cb), np.nan) for k in MODELS} for key in BASES}
    for i, (_, train, fold) in enumerate(partitions(cb, tv, valid, mapping)):
        ids = fold.ids
        if (group[ids] != -1).any():
            raise ValueError('Multiple predictions for a pair.')
        group[ids] = i
        for base, b in primary.items():
            block = totals[base]
            block['raw'][ids] = b[ids].sum(axis=1)
            for name, pred in contact_controls(y, b, maps, train, ids):
                block['global' if name == 'matched' else name][ids] = pred.sum(axis=1)
            fit = calibrate(y[train], b[train], [g[train]])
            all_sites = b[ids] * fit.factors([g[ids]])
            block['all_global'][ids] = all_sites.sum(axis=1)
            for name, pred, _ in moved(all_sites, fold, weights[base]):
                block[name][ids] = pred
    if (group < 0).any():
        raise ValueError('Missing predictions.')
    data['group'] = group
    for base in BASES:
        for name, predictions in totals[base].items():
            data[base + '/' + name] = predictions
    return data


def verify(data, expected):
    distances = data['dist_bl']
    if distances.ndim != 1 or not np.isfinite(distances).all() or (distances < 0.).any():
        raise ValueError('Invalid distances.')
    band = np.searchsorted(np.quantile(distances, [.25, .50, .75]), distances)
    if (data['pairs'].shape != (len(band), 2) or len(np.unique(data['pairs'], axis=0)) != len(band)
            or not np.array_equal(np.unique(data['group']), np.arange(15))):
        raise ValueError('Incomplete clade predictions.')
    for label in BASES:
        old = expected[expected.baseline == label].set_index('model').loc[MODELS]
        raw = data[label + '/raw']
        frame = pd.DataFrame({**{k: data[k] for k in COLUMNS}, label: raw,
                              label + ':value:allocation': np.zeros(len(band))})
        rows = []
        for name in MODELS:
            value = data[label + '/' + name]
            np.testing.assert_array_equal(value > 0., raw > 0.)
            frame[label + ':value'] = value
            rows.append(score(frame, band, label, 'value'))
        np.testing.assert_allclose(pd.DataFrame(rows)[CHECK], old[CHECK], rtol=1.e-8, atol=1.e-10, equal_nan=True)


def load(path, panel, gene, source, expected):
    with np.load(path, allow_pickle=False) as z:
        for key, value in [('source', source), ('panel', panel), ('gene', gene)]:
            if str(z[key]) != value:
                raise ValueError('Mismatched distance inputs.')
        data = {k: z[k] for k in z.files if k not in ['source', 'panel', 'gene']}
    verify(data, expected[expected.dataset == gene])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=COHORTS)
    parser.add_argument('fits', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    expected, _ = reference(args.panel)
    _, coords = sample('validation' if args.panel == SUPPLEMENT else args.panel)
    source = signature()
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    for gene in sorted(expected.dataset.unique()):
        root = args.fits.resolve() / gene
        path = out / (gene + '.npz')
        if not path.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), path.with_suffix('.log').open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                data = rebuild(root, args.panel, coords)
                temporary = Path(tmp) / path.name
                np.savez_compressed(temporary, panel=args.panel, gene=gene, source=source, **data)
                load(temporary, args.panel, gene, source, expected)
                temporary.replace(path)
        record = load(path, args.panel, gene, source, expected)
        print(args.panel, gene, len(record['group']), 'pairs verified', flush=True)


if __name__ == '__main__':
    main()
