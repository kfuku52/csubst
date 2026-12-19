"""Collect the overlapping studies once per estimator, checking controls and paired contrasts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from compose import BASES, MODELS, registry
from adaptive import METHODS
from conditional import PANELS
from relaxed import EXPANDED

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_pair_traits'))
from traits import MODELS as PAIR_MODELS

LABELS = {'comp': ['none', 'fixed', *MODELS], 'relaxed': list(EXPANDED), 'adaptive': METHODS,
          'traits': ['pair_' + m for m in PAIR_MODELS]}
KEY = ['dataset', 'baseline', 'model']
COLUMNS = ['panel', *KEY, 'pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s',
           'q1', 'q2', 'q3', 'q4', 'abs_log_ratio', 'profile_rms',
           'count_gain', 'odds_gain', 'allocation_gain', 'joint_gain']


def controls(main, extra):
    a, b = main.set_index(KEY).sort_index(), extra.set_index(KEY).sort_index()
    match = a.index.intersection(b.index)
    if len(match) == 0:
        raise ValueError('No shared primary controls.')
    pd.testing.assert_frame_equal(a.loc[match, b.columns], b.loc[match], check_dtype=False,
                                  check_exact=False, rtol=1.e-9, atol=1.e-12)


def pair_names(table):
    # The old site VAP totals were called "fixed" in the pair study.
    # Its controls compare totals only. Their site scores come from the
    # original site study, not the deliberately fixed allocations.
    names = {'none': 'none', 'fixed': 'VAP', **{k: 'pair_' + k for k in PAIR_MODELS}}
    for col in ['model', 'control']:
        if col in table:
            if not table[col].isin(names).all():
                raise ValueError('Unexpected direct pair estimator.')
            table[col] = table[col].map(names)
    return table


def assemble(root, panel):
    genes, _ = registry(panel)
    models, scores, sensitivity = [], [], []
    for study, added in LABELS.items():
        directory = root / f'{study}-summary-{panel}'
        frame = pd.read_table(directory / 'genes.tsv')
        if study == 'traits':
            frame = pair_names(frame)[COLUMNS[:-2]]
        else:
            frame = frame[COLUMNS]
        if set(frame.panel) != {panel}:
            raise ValueError('Inconsistent panel names.')
        if models:
            controls(models[0], frame)
        selected = frame[frame.model.isin(added)].copy()
        if study == 'traits':
            selected['allocation_gain'] = 0.
            selected['joint_gain'] = selected.count_gain
        wanted = pd.MultiIndex.from_product([genes, BASES, added])
        if frame.duplicated(KEY).any() or set(selected.set_index(KEY).index) != set(wanted):
            raise ValueError('Unexpected or missing estimator.')
        models.append(selected)
        for name, destination in [('contrasts', scores), ('sensitivity', sensitivity)]:
            path = directory / (name + '.tsv')
            if name == 'sensitivity' and not path.exists():
                continue
            block = pd.read_table(path).assign(study=study, panel=panel)
            destination.append(pair_names(block) if study == 'traits' else block)
    if sensitivity and len(sensitivity) != len(LABELS):
        raise ValueError('Partial fit-quality comparison.')
    data = pd.concat(models)
    summary = pd.concat(scores)
    reference = data.set_index(KEY)
    # Recompute mean differences from the compact exported records.
    for r in summary.itertuples():
        a = reference.loc[[(g, r.baseline, r.model) for g in genes], r.metric].to_numpy()
        b = reference.loc[[(g, r.baseline, r.control) for g in genes], r.metric].to_numpy()
        sign = -1. if r.metric in ['abs_log_ratio', 'profile_rms'] else 1.
        valid = np.isfinite(a-b)
        if valid.sum() != r.valid or r.valid + r.undefined != len(genes):
            raise ValueError('Inconsistent count of comparable genes.')
        if r.valid:
            # These are 10-significant-figure tables. Compare rounding
            # intervals for two separate displayed values and their gain.
            delta = sign * (a[valid] - b[valid])
            error = 5.e-10 * (np.abs(a[valid]) + np.abs(b[valid]) + abs(r.gain))
            if abs(delta.mean() - r.gain) > error.mean() + 1.e-14:
                raise AssertionError(f'Inconsistent reported contrast for {r.model} and {r.control}.')
    coefficients = pd.read_table(root / f'adaptive-summary-{panel}' / 'strengths.tsv').assign(panel=panel)
    tables = dict(genes=data, contrasts=summary, strengths=coefficients)
    if sensitivity:
        tables['sensitivity'] = pd.concat(sensitivity)
    return tables


def collate(root, out, panels):
    tables = [assemble(root, p) for p in panels]
    out.mkdir()
    for title in ['genes', 'contrasts', 'strengths', 'sensitivity']:
        frames = [v[title] for v in tables if title in v]
        if frames:
            combined = pd.concat(frames)
            combined = combined[['panel', *combined.columns.drop('panel')]]
            combined.to_csv(out / (title + '.tsv'), sep='\t', na_rep='NA', index=False, float_format='%.10g')
            print(title, len(combined), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--panels', choices=PANELS, nargs='+', default=PANELS)
    args = parser.parse_args()
    collate(args.root, args.out, args.panels)
