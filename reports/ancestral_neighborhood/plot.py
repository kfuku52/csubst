"""Compare changes in distance profiles and predictive scores."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(table, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.1))
    methods = [('none', 'Unadjusted', '#364759', 'o'), ('contact', '3D neighbors', '#c3551d', 's'),
               ('within_contact', '3D, pair totals fixed in fit', '#7050a5', 'D'),
               ('global', 'Whole sequence', '#007c77', '^')]
    for col, name in enumerate(['PEPC', 'PGK']):
        data = table[table.dataset == name].set_index('model')
        ax = axes[0, col]
        for model, label, color, marker in methods:
            ax.plot(np.arange(4), data.loc[model, ['q1', 'q2', 'q3', 'q4']].astype(float),
                    lw=2, marker=marker, color=color, label=label, ms=5.5)
        ax.set_title(f'{name}    ·    {data.at["none", "pairs"]:,} pairs', weight='bold')
        ax.set_xticks(range(4), ['Q1 near', 'Q2', 'Q3', 'Q4 far'])
        ax.set_ylim(1.1, 2.65)
        ax.set_xlabel('Parent distance quartile', labelpad=6)
        ax.grid(axis='y', color='#e2e8ec')
        ax = axes[1, col]
        controls = methods[1:] + [('sequence', 'Linear neighbors', '#8396a4', ''),
                                  ('tree', 'Tree distance', '#8396a4', '')]
        x = data.loc[[m[0] for m in controls], 'count_gain'].to_numpy() * 1000
        y = np.arange(len(x))[::-1]
        ax.barh(y, x, color=[m[2] for m in controls], height=.56)
        ax.axvline(0., color='#435869', lw=.9)
        ax.set_yticks(y, ['3D neighbors', '3D, fixed totals', 'Whole sequence', 'Linear neighbors', 'Tree distance']
                      if not col else [])
        for v, row in zip(x, y):
            ax.text(v + (.45 if v >= 0 else -.45), row, f'{v:+.2f}', va='center',
                    ha='left' if v >= 0 else 'right', fontsize=9)
        ax.set_xlim(-7, 25)
        ax.set_xticks([-5, 0, 5, 10, 15, 20])
        ax.set_xlabel('N count log score gain (× 1,000)', labelpad=6)
        for ax in axes[:, col]:
            ax.spines[['left', 'top', 'right']].set_visible(False)
            ax.spines['bottom'].set_color('#b9c4cd')
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5)
    axes[0, 0].set_ylabel('Pooled ωC', labelpad=10)
    fig.suptitle('Ancestral neighborhood correction on held-out branch pairs', fontsize=15, weight='bold', y=.98)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.53, .94),
               ncol=4, frameon=False, fontsize=10)
    fig.text(.54, .027, 'Positive scores indicate better prediction of N matches per observed event.',
             ha='center', fontsize=10)
    fig.subplots_adjust(top=.81, bottom=.145, left=.15, right=.965, wspace=.17, hspace=.43)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work
    table = pd.read_table(work / 'summary.tsv')
    plot(table[(table.baseline == 'N') & (table.subset == 'all')], work / 'results.png')
