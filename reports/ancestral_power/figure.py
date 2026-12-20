"""Paired power differences with both threshold and evaluation uncertainty."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
frames = {}
for panel in ('independent', 'correlated'):
    t = pd.read_table(root / panel / 'design_mean.tsv')
    frames[panel] = t[t.alpha == 0.].set_index(['k', 'method', 'a', 'b'])

colors = ['#2167a4', '#ae4a18']
ink = '#142f42'
fig, axes = plt.subplots(1, 2, figsize=(10, 5.25), sharey=True)
fig.subplots_adjust(left=.17, right=.969, top=.735, bottom=.218, wspace=.14)
fig.text(.035, .923, 'Does robust weighting preserve detection power?', size=17, color=ink, weight='bold')
fig.text(.035, .855, 'Percentage-point change in detection rate at a nominal 5% false-positive rate',
         size=11, color=ink)
models = [(k, m) for k in (2, 3) for m in ('codon', 'empirical_all')]
for ax, (a, b, title) in zip(axes, [('ordinary', 'en', 'Ordinary correction vs. uncorrected'),
                                    ('combined', 'ordinary', 'Combined vs. ordinary correction')], strict=True):
    ax.set_title(title, color=ink, fontsize=12, pad=9, weight='bold')
    ax.axvline(0., c=ink, lw=1, zorder=1)
    for r in (1, 3):
        ax.axhspan(r-.5, r+.5, color='#f0f4f7', zorder=-1)
    extent = 0.
    for i, (name, frame) in enumerate(frames.items()):
        values = np.array([frame.loc[(k, m, a, b), ['change', 'lo', 'hi']].to_numpy(dtype=float)
                           for k, m in models])*100.
        delta, lo, hi = values.T
        extent = max(extent, np.abs(values).max())
        ax.errorbar(delta, np.arange(4)+(.16 if i else -.16), xerr=[delta-lo, hi-delta],
                    fmt='s' if i else 'o', color=colors[i], elinewidth=1.8, markersize=6, capsize=3,
                    label=('Independent background', 'Distance-correlated background')[i])
    limit = max(4, int(np.ceil(extent+.12)))
    ax.set_xlim(-limit, limit)
    ax.set_xticks(np.arange(-limit,limit+1,max(1, round(limit/3))) if limit < 5 else np.linspace(-limit,limit,5))
    ax.set_yticks(range(4), [f'{k} branches   '+('Codon' if m == 'codon' else 'Urn') for k, m in models])
    ax.set_ylim(3.5, -.5)
    ax.grid(axis='x', alpha=.24)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=ink)
    ax.spines[:].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=2, frameon=False, loc='lower center', bbox_to_anchor=(.5, .051),
           fontsize=10, labelcolor=ink, columnspacing=3)
fig.text(.5, .026, 'Points average six signal settings. Bars show 95% paired bootstrap intervals. Positive values favor the first method.',
         ha='center', color=ink, fontsize=9)
fig.savefig(root / 'power.png', dpi=150)
