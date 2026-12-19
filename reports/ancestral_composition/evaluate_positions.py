"""Separate variability across shuffled layouts from uncertainty across whole genes."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import position_controls as pc
from distance_profile import bounds, frequencies, weighted_mean


def records(root, panel, genes, reference):
    sources = [Path(pc.__file__), pc.HERE / 'all_weights.tsv', pc.HERE / 'all_sites.py', pc.HERE / 'compose.py']
    current = hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    values, diagnostic = [], []
    for gene in genes:
        with np.load(root / f'{panel}-{gene}.npz', allow_pickle=False) as data:
            if (str(data['fingerprint']) != current or str(data['panel']) != panel
                    or str(data['gene']) != gene):
                raise ValueError('Incompatible result file.')
            pc.verify(data, reference[reference.dataset == gene])
            values.append(data['values'])
            audit = data['audit'].mean(axis=1)
            if data['mapped'] and (not np.isfinite(audit).all() or ((audit < 0.) | (audit > 1.)).any()):
                raise ValueError('Invalid displacement.')
            for label, row in zip(pc.CONTROLS, audit, strict=True):
                diagnostic.append(dict(panel=panel, dataset=gene, control=label, mapped=int(data['mapped']),
                                       **dict(zip(pc.DIAGNOSTICS, row, strict=True))))
    return np.stack(values), diagnostic


def compare(observed, control, weights):
    """Positive differences favor the real locations, with all draws on the same genes."""
    delta = observed[:, None] - control
    if delta.ndim != 2:
        raise ValueError('Expected one column per control layout.')
    valid = np.isfinite(delta).all(axis=1)
    changes = np.where(valid, delta.mean(axis=1), np.nan)
    means = weighted_mean(weights, changes)
    lo, hi = bounds(means) if valid.sum() > 1 else (np.nan, np.nan)
    bands = [np.nan, np.nan]
    if valid.any() and control.shape[1] > 1:
        bands = np.quantile(delta[valid].mean(axis=0), [.025, .975])
    return dict(valid=valid.sum(), undefined=(~valid).sum(), wins=(changes > 0.).sum(), ties=(changes == 0.).sum(),
                gain=means[0], median=np.median(changes[valid]) if valid.any() else np.nan, low=lo, high=hi,
                layout_low=bands[0], layout_high=bands[1])


def evaluate(panel, genes, values):
    genes_data, effects = [], []
    weights = frequencies(len(genes), np.random.default_rng(91183), 10000)
    for i, base in enumerate(pc.BASES):
        for j, metric in enumerate(pc.METRICS):
            block = values[:, i, :, j]
            sign = -1. if metric in ('abs_log_ratio', 'profile_rms') else 1.
            controls = {'VA': block[:, :1], **dict(zip(pc.CONTROLS, np.split(block[:, 2:], len(pc.CONTROLS),
                                                                            axis=1), strict=True))}
            keys = dict(panel=panel, baseline=base, metric=metric)
            for label, item in controls.items():
                change = compare(sign * block[:, 1], sign * item, weights)
                effects.append(dict(**keys, control=label, **change))
            means = {label: item.mean(axis=1) for label, item in controls.items()}
            for k, gene in enumerate(genes):
                genes_data.append(dict(**keys, dataset=gene, VAP=block[k, 1],
                                       **{label: v[k] for label, v in means.items()}))
    return genes_data, effects


def summarize(root, out):
    reference = pd.read_table(pc.HERE / 'shrink_genes.tsv')
    tables = dict(genes=[], effects=[], displacements=[])
    for panel in pc.SAMPLES:
        genes, _ = pc.setup(panel)
        values, audit = records(root, panel, genes, reference[reference.panel == panel])
        scores, effects = evaluate(panel, genes, values)
        tables['genes'].extend(scores)
        tables['effects'].extend(effects)
        tables['displacements'].extend(audit)
    out.mkdir()
    for title, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / ('position_' + title + '.tsv'), sep='\t', index=False, na_rep='NA',
                                  float_format='%.10g')
        print(title, len(rows), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
