"""Reconstruct raw profiles and check sparse-band and direction sensitivity across all panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bands import BASES, FIELDS, SAMPLES, setup
from distance_profile import QUARTILES, bounds, dispersion, frequencies, weighted_mean

REPORTS = Path(__file__).resolve().parents[1]
TESTS = [('contact', 'none'), ('global', 'none'), ('pair_VA', 'global'), ('pair_VAP', 'pair_VA'),
         ('site_VAP', 'site_VA'), ('damped_pair_VA', 'pair_VA'), ('damped_pair_VAP', 'pair_VAP')]
METRICS = ['abs_log_ratio', 'profile_rms']


def verify(block, previous, genes):
    keys = ['dataset', 'quartile']
    frame = block.set_index(keys).sort_index()
    wanted = pd.MultiIndex.from_product([genes, range(1, 5)])
    if not frame.index.is_unique or set(frame.index) != set(wanted):
        raise ValueError('Incomplete quartile assignments.')
    anchor = previous[previous.model == 'none'].set_index('dataset').loc[genes]
    columns = ['pairs', *FIELDS]
    np.testing.assert_allclose(frame.groupby(level=0)[columns].sum(), anchor[columns], rtol=1.e-9, atol=1.e-12)
    raw = frame.omegaC.unstack().to_numpy()
    np.testing.assert_allclose(raw, anchor[QUARTILES], rtol=1.e-9, atol=1.e-12, equal_nan=True)
    for _, rows in frame.groupby(level=0):
        distances = rows.loc[rows.pairs > 0, ['minimum', 'median', 'maximum']].to_numpy()
        if not np.isfinite(distances).all() or (np.diff(distances.ravel()) < 0.).any():
            raise ValueError('Invalid distance ordering.')
        if (distances[:-1, -1] >= distances[1:, 0]).any():
            raise ValueError('Distance ties must remain in a single band.')
    return frame.groupby(level=0)[FIELDS].min().min(axis=1).loc[genes]


def measurements(frame, genes):
    methods = {k for test in TESTS for k in test}
    result = {}
    for name in methods:
        group = frame[frame.model == name].set_index('dataset')
        if not group.index.is_unique or set(group.index) != set(genes):
            raise ValueError('Missing or duplicate estimator.')
        group = group.loc[genes]
        q = group[QUARTILES].to_numpy(float)
        logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
        signed = logs[:, 0] - logs[:, -1]
        metrics = np.column_stack([np.abs(signed), dispersion(logs)[:, 0]])
        np.testing.assert_allclose(metrics, group[METRICS], atol=1.e-9, rtol=1.e-9, equal_nan=True)
        result[name] = (signed, group[METRICS].to_numpy())
    return result


def compare(data, eligible):
    n = int(eligible.sum())
    weights = frequencies(n, np.random.default_rng(91183), 10000) if n else None
    for model, control in TESTS:
        a, before = data[control]
        b, after = data[model]
        change = (before - after)[eligible]
        signed = np.column_stack([a, b])[eligible]
        flips = np.isfinite(signed).all(axis=1) & (signed[:, 0]*signed[:, 1] < 0.)
        for i, metric in enumerate(METRICS):
            values = change[:, i]
            good = values[np.isfinite(values)]
            k = len(good)
            means = weighted_mean(weights, values) if n else np.array([np.nan])
            lo, hi = bounds(means) if k > 1 else (np.nan, np.nan)
            deletions = (good.sum()-good) / (k-1) if k > 1 else np.array([np.nan])
            yield dict(model=model, control=control, metric=metric, eligible=n, valid=k, undefined=n-k,
                       wins=(good > 0.).sum(), gain=means[0], low=lo, high=hi,
                       median=np.median(good) if k else np.nan, omit_min=deletions.min(), omit_max=deletions.max(),
                       reversals=flips.sum() if i == 0 else np.nan,
                       overshoots=(flips & (values < 0.)).sum() if i == 0 else np.nan)


def run(args):
    base = pd.read_table(REPORTS / 'ancestral_composition/shrink_genes.tsv')
    outside = pd.read_table(REPORTS / 'ancestral_replication/nonmammals/genes.tsv').assign(panel='outside')
    all_contacts = pd.concat([pd.read_table(args.overview), outside])
    models = pd.concat([base, all_contacts[all_contacts.model == 'contact']])
    tables, results = [], []
    for panel in SAMPLES:
        genes, _ = setup(panel)
        directory = args.root / ('bands-' + panel)
        frame = pd.concat([pd.read_table(directory / (gene + '.tsv')) for gene in genes])
        if set(frame.panel) != {panel} or set(frame.baseline) != set(BASES):
            raise ValueError('Unexpected band tables.')
        tables.append(frame)
        for label in BASES:
            block = models[(models.panel == panel) & (models.baseline == label)]
            minimum = verify(frame[frame.baseline == label], block, genes)
            estimates = measurements(block, genes)
            for floor in [0, 1, 5]:
                keep = minimum.to_numpy() >= floor
                results.extend(dict(panel=panel, baseline=label, floor=floor, **row) for row in compare(estimates, keep))
                print(panel, label, floor, keep.sum(), 'of', len(genes))
    args.out.mkdir()
    for key, data in dict(bands=pd.concat(tables), support=pd.DataFrame(results)).items():
        data.to_csv(args.out / (key + '.tsv'), sep='\t', index=False, float_format='%.10g', na_rep='NA')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['root', 'overview', 'out']:
        parser.add_argument(field, type=Path)
    run(parser.parse_args())
