"""Show the change in the distance contrast alongside the held-out conditional N/S score."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from plot_effects import INK, TEAL, limits

MODELS = [('empirical_all', 'Empirical urn', TEAL, 'o'), ('codon', 'Codon model', '#934208', 'D')]
OUTCOMES = [('abs_log_ratio', 'Reduction in |log(near ωC / far ωC)|', 1.),
            ('odds_gain', 'N/S log score gain per 1,000 N matches', 1000.)]
PANELS = [
    ('Compared with no adjustment',
     [('Contact decay', 'decay_contact', 'none'), ('Whole-sequence decay', 'decay_global', 'none')]),
    ('Compared with the corresponding whole-sequence model',
     [('Add contacts to the decay', 'decay_global+contact', 'decay_global'),
      ('Bounded agreement', 'bounded_contact', 'bounded_global'),
      ('N/S-calibrated decay', 'odds_decay_global+contact', 'odds_decay_global'),
      ('N/S-calibrated agreement', 'odds_bounded_global+contact', 'odds_bounded_global')])]


def inputs(source):
    data = pd.concat([pd.read_table(source / (key + '.tsv')) for key in ['contrasts', 'odds_contrasts']])
    index = ['baseline', 'candidate', 'control', 'metric']
    subset = data[data.subset == 'non_sister'].set_index(index).sort_index()
    if not subset.index.is_unique:
        raise ValueError('Duplicate comparisons.')
    selected = []
    for panel, group in PANELS:
        for label, candidate, control in group:
            for method, *_ in MODELS:
                for metric, _, _ in OUTCOMES:
                    record = subset.loc[(method, candidate, control, metric)].to_dict()
                    selected.append(dict(panel=panel, label=label, baseline=method, candidate=candidate,
                                         control=control, metric=metric, **record))
    return pd.DataFrame(selected)


def draw(ax, data, labels, metric, factor, show_labels):
    block = data[data.metric == metric]
    defined = block[block.genes > 0]
    values = defined[['mean', 'low', 'high']].to_numpy().ravel() * factor
    if not np.isfinite(values).all() or not len(values):
        raise ValueError('No complete interval.')
    left, right = limits(values)
    if np.all(values == 0.):
        left, right = -.1, .1
    ax.set(xlim=(left, right), ylim=(len(labels) - .5, -.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis='x', color='#DEE5E9', linewidth=.7)
    ax.axvline(0., color=INK, lw=1.1)
    for i in range(len(labels) - 1):
        ax.axhline(i + .5, color='#DEE5E9', lw=.75)
    for j, (method, _, color, marker) in enumerate(MODELS):
        points = block[block.baseline == method].set_index('label').loc[labels]
        for i, row in enumerate(points.itertuples()):
            height = i + (j - .5) * .31
            if row.genes == 0:
                ax.text(0, height, 'Undefined', va='center', color=color)
                continue
            ax.plot(factor * np.array([row.low, row.high]), [height, height], color=color, lw=2.1,
                    solid_capstyle='round', zorder=3)
            ax.plot(factor * row.mean, height, marker=marker, mec='white', ms=8., color=color, zorder=4)
    ax.set_yticks(range(len(labels)), labels=labels if show_labels else [''] * len(labels))
    ax.tick_params(axis='y', length=0, labelsize=11., colors=INK, pad=11.)
    ax.tick_params(axis='x', length=0, labelsize=9.5, colors=INK, pad=7.)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), gridspec_kw={'height_ratios': [1., 2.]})
    fig.subplots_adjust(left=.259, right=.971, bottom=.158, top=.749, wspace=.16, hspace=.6)
    fig.text(.038, .942, 'Does 3D information help on held-out branches?', color=INK, fontsize=20, weight='bold')
    fig.text(.038, .896, 'Points show mean paired changes. A value to the right of zero favors the change.',
             color=INK, fontsize=11.5)
    for x, (_, name, color, marker) in zip([.043, .215], MODELS, strict=True):
        axes[0, 0].plot([x], [.853], marker=marker, ms=8., color=color, transform=fig.transFigure, clip_on=False)
        fig.text(x + .013, .853, name, color=color, va='center', fontsize=11, weight='bold')
    fig.text(.405, .853, 'Whiskers show paired 95% intervals from 10,000 resamples of proteins.',
             color=INK, va='center', fontsize=10.5)
    for row, (title, group) in enumerate(PANELS):
        block = data[data.panel == title]
        labels = [item[0] for item in group]
        for col, (metric, name, multiplier) in enumerate(OUTCOMES):
            draw(axes[row, col], block, labels, metric, multiplier, col == 0)
            axes[row, col].set_title(name, color=INK, fontsize=10.6, pad=10.)
        fig.text(.038, axes[row, 0].get_position().y1 + .055, title, color=INK, fontsize=13., weight='bold')
    count = (data.genes + data.undefined).unique()
    if len(count) != 1:
        raise ValueError('Inconsistent protein totals.')
    defined = str(int(data.genes.min())) if data.genes.min() == data.genes.max() else (
        f'{int(data.genes.min())}–{int(data.genes.max())}')
    fig.text(.038, .077, f'{defined} of {int(count[0])} proteins with defined contrasts   ·   '
             'Sisters excluded from training and scoring   ·   Axes vary by panel', color=INK, fontsize=10.)
    fig.text(.038, .038, 'Near and far refer to Q1 and Q4 of parent distance. A smaller contrast does not '
             'establish that the estimates are more accurate.', color=INK, fontsize=10.)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    source = inputs(args.summary)
    args.out.mkdir()
    source.to_csv(args.out / 'effects.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    plot(source, args.out / 'effects.png')
