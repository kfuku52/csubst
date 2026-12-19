"""Plot the pre-specified sample, keeping the full triplet comparison separate."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
t = pd.read_table(root / 'summary.tsv')
t = t[t.panel == 'mammals'].set_index(['method', 'stat', 'k'])
rows = [(m, s+'2'+d) for m in ['codon', 'empirical_all']
        for s in (['any', 'spe', 'dif'] if m == 'codon' else ['any']) for d in ['spe', 'any', 'dif']]
fig, axes = plt.subplots(1, 2, figsize=(10, 6.4))
fig.subplots_adjust(left=.225, right=.975, top=.765, bottom=.115, wspace=.12)
ink = '#192e40'
fig.text(.034, .929, 'Whole-sequence correction across 43 mammalian proteins',
         fontsize=17, weight='bold', color=ink)
fig.text(.034, .875, 'All eligible pairs and 4,096 combinations per protein at each higher arity. '
         'Fits include the evaluated branches.', fontsize=10, color=ink)
for i, (ax, title, key, colors, lo, hi) in enumerate(zip(
        axes, ['Mean reduction in |ln(near/far)|', 'Proteins with all 16 counts ≥ 1'],
        ['gain', 'mass1'], [['#c8653d', '#fffaf5', '#13796b'], ['#fafbfc', '#adc9e5', '#25558d']],
        [-.16, 0], [.16, 43], strict=True)):
    mat = np.array([[t.loc[(m, s, k), key] for k in range(2, 7)] for m, s in rows])
    palette = LinearSegmentedColormap.from_list(key, colors)
    norm = Normalize(lo, hi)
    ax.imshow(mat, cmap=palette, norm=norm, aspect='auto')
    for (r, c), val in np.ndenumerate(mat):
        label = f'{val:+.3f}' if i == 0 else str(int(val))
        ax.text(c, r, label.replace('-', '−'), ha='center', va='center', fontsize=10,
                color='white' if norm(val) > .82 else ink)
    ax.set_title(title, color=ink, fontsize=12, weight='bold', pad=13)
    ax.set_xticks(range(5), [f'K = {k}' for k in range(2, 7)])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)), [s for _, s in rows] if not i else ['']*len(rows))
    for j in np.arange(.5, len(rows)-1):
        ax.axhline(j, color='white', lw=3 if j == 8.5 else 1)
    for j in np.arange(.5, 4):
        ax.axvline(j, color='white', lw=1)
    ax.tick_params(axis='both', length=0, labelsize=10, pad=7, colors=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
for y, name in [(0, 'Codon'), (9, 'Urn')]:
    axes[0].text(-2.01, y, name, ha='right', va='center', color=ink, weight='bold', fontsize=11)
fig.text(.034, .052, 'Green indicates a smaller distance contrast. Blue counts proteins with observed and expected N and S ≥ 1 in every quartile.',
         color=ink, fontsize=9.5)
fig.text(.034, .022, 'Urn uses empirical_all. Positive changes in sparse categories give little evidence of reliable estimation.',
         color=ink, fontsize=9.5)
fig.savefig(root / 'arity.png', dpi=160)
