"""Bound the maximum allocation gain and direction of a nonnegative structural tilt."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_smooth import read as read_smooth
from evaluate_transfer import read as read_side
from smooth import GRID, REPORTS


def direction(curve):
    """Use the second difference at 0, h and 2h to bound the derivative at 0."""
    h = GRID[1]
    if GRID[0] != 0. or GRID[2] != 2. * h:
        raise ValueError('The first two intervals must have equal width and start at zero.')
    s = (curve[1] - curve[0]) / h
    q = max(0., 2. * curve[1] - curve[0] - curve[2])
    x = np.array([2. * h, -2. * h])
    f = (np.expm1(x) - x) / np.expm1(x)**2
    return s + q * f / h


def enclosure(curve):
    """Evaluate both the secant and curvature envelopes, interval by interval."""
    curve = np.asarray(curve, dtype=float)
    if curve.shape != (len(GRID),) or not np.isfinite(curve).all():
        raise ValueError('Need one finite score per trial.')
    widths = np.diff(GRID)
    slopes = np.diff(curve) / widths
    if abs(curve[0]) > 1.e-12 or (np.diff(slopes) > 1.e-11).any() or np.max(np.abs(slopes)) > 2. + 1.e-11:
        raise ValueError('Not a concave allocation gain for a predictor in [-1,1].')
    low, high = direction(curve)
    maximum = curve.max()
    for i, (m, w) in enumerate(zip(slopes, widths, strict=True)):
        a, b = curve[i:i+2]
        left = max(m, slopes[i-1] if i else high)
        right = min(m, slopes[i+1] if i+1 < len(slopes) else -2.)
        if left <= 0.:
            lines = a
        elif right >= 0.:
            lines = b
        else:
            crossing = (b - a - right * w) / (left - right)
            lines = a + left * crossing
        x = np.clip(m + w / 2., 0., w)
        parabola = a + m * x + .5 * x * (w - x)
        maximum = max(maximum, min(lines, parabola))
    return dict(slope_low=low, slope_high=high, grid_best=GRID[np.argmax(curve)],
                lower=curve.max(), upper=maximum, missed=maximum - curve.max())


def summary(data, genes):
    rows = []
    selected = data[data.subset == 'all']
    for (baseline, term), group in selected.groupby(['baseline', 'term']):
        table = group.pivot(index='dataset', columns='gamma', values='allocation_gain')
        values = table.loc[genes, list(GRID)].to_numpy()
        valid = np.isfinite(values).all(axis=1)
        common = dict(baseline=baseline, term=term, genes=valid.sum(), undefined=(~valid).sum())
        if not valid.any():
            rows.append(common)
            continue
        sample = values[valid]
        for vector in sample:
            enclosure(vector)
        full = enclosure(sample.mean(axis=0))
        # Excluding a protein with an undefined curve leaves the full fit unchanged.
        fits = []
        for i in range(len(genes)):
            other = valid.copy()
            other[i] = False
            if other.any():
                fits.append(enclosure(values[other].mean(axis=0)))
        rows.append(dict(**common, **full, training_panels=len(fits),
                         nonpositive=sum(r['slope_high'] < -1.e-11 for r in fits),
                         positive=sum(r['slope_low'] > 1.e-11 for r in fits)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', type=Path)
    parser.add_argument('smooth', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    meta = pd.read_table(REPORTS / 'ancestral_enzymes/manifest.tsv')
    genes = ['PEPC', 'PGK'] if args.controls else sorted(meta[meta.status == 'included'].gene)
    frames = []
    for label, reader, path in [('side', read_side, args.side), ('smooth', read_smooth, args.smooth)]:
        table = summary(reader(path, genes), genes)
        table.insert(0, 'study', label)
        frames.append(table)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(args.output, sep='\t', index=False, mode='x', na_rep='NA', float_format='%.12g')
    print(len(combined), 'allocation objectives evaluated.')


if __name__ == '__main__':
    main()
