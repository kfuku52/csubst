"""Does a smaller near/far contrast coincide with better held-out prediction?"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

INK = '#183444'
NEUTRAL = '#748597'
TEAL = '#007367'
PANEL = '#E7F4EE'
MODELS = [('N', 'N-only urn'), ('codon', 'Codon model')]
TESTS = [('contact', 'none', 'Contacts vs. unadjusted'),
         ('global+contact', 'global', 'Adding contacts to global divergence')]


def effects(data):
    records = []
    for baseline, _ in MODELS:
        subset = data[(data.subset == 'all') & (data.baseline == baseline)]
        for alternative, reference, _ in TESTS:
            a = subset[subset.model == alternative].set_index('dataset').sort_index()
            b = subset[subset.model == reference].set_index('dataset').sort_index()
            pd.testing.assert_index_equal(a.index, b.index)
            np.testing.assert_array_equal(a.observed_n, b.observed_n)
            if not len(a) or a.index.has_duplicates:
                raise ValueError('Expected one score per dataset and condition.')
            table = pd.DataFrame(dict(contrast_reduction=b.abs_log_ratio - a.abs_log_ratio,
                                      score_gain=a.count_gain - b.count_gain,
                                      site_gain=a.allocation_gain - b.allocation_gain,
                                      observed_n=a.observed_n))
            table['baseline'], table['candidate'], table['control'] = baseline, alternative, reference
            table['complete'] = np.isfinite(table[['score_gain', 'contrast_reduction']]).all(axis=1)
            table['joint_gain'] = (table.score_gain > 0) & (table.contrast_reduction > 0) & table.complete
            records.append(table.reset_index())
    return pd.concat(records, ignore_index=True)


def limits(values):
    bottom, top = min(values.min(), 0.), max(values.max(), 0.)
    span = top - bottom if top > bottom else 1.
    return bottom - .11 * span, top + .11 * span


def draw(ax, data, title):
    complete = data[data.complete]
    x = complete.contrast_reduction.to_numpy()
    y = 1000 * complete.score_gain.to_numpy()
    positive = complete.joint_gain.to_numpy()
    if not len(x):
        raise ValueError('No jointly defined contrast and score.')
    low, high = limits(x)
    floor, ceiling = limits(y)
    ax.set(xlim=(low, high), ylim=(floor, ceiling))
    ax.fill_between([0., high], [0., 0.], [ceiling, ceiling], color=PANEL, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(color='#DCE4E7', linewidth=.6)
    ax.axhline(0., color=INK, alpha=.74, lw=1.)
    ax.axvline(0., color=INK, alpha=.74, lw=1.)
    for mask, color, marker in [(~positive, NEUTRAL, 'o'), (positive, TEAL, 'D')]:
        ax.scatter(x[mask], y[mask], c=color, marker=marker, s=42, linewidths=.8, edgecolors='white',
                   alpha=.9, zorder=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis='both', length=0, labelsize=9.5, pad=5, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=12, color=INK, loc='left', pad=25, weight='bold')
    ties = ((x == 0) & (y == 0)).sum()
    summary = f'{positive.sum()} of {len(x)} improved on both measures'
    if ties:
        summary += f'   ·   {ties} at the origin'
    if len(data) > len(x):
        summary += f'   ·   {len(data) - len(x)} undefined'
    ax.text(0, 1.037, summary, transform=ax.transAxes, color=TEAL, fontsize=10)


def plot(frame, output):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    fig.subplots_adjust(left=.104, right=.97, bottom=.155, top=.81, wspace=.20, hspace=.47)
    fig.text(.045, .937, 'Do contact corrections improve both outcomes?', color=INK,
             fontsize=20, weight='bold')
    fig.text(.045, .892, 'Each point is one protein. Diamonds show a smaller distance contrast and a better '
             'prediction of N matches.', fontsize=11.5, color=INK)
    for i, (baseline, label) in enumerate(MODELS):
        for j, (candidate, _, comparison) in enumerate(TESTS):
            data = frame[(frame.baseline == baseline) & (frame.candidate == candidate)]
            draw(axes[i, j], data, f'{label}   /   {comparison}')
    fig.text(.026, .481, 'N count log-score gain per 1,000 N matches', ha='center', va='center',
             fontsize=11.2, color=INK, rotation=90)
    fig.text(.54, .081, 'Reduction in |log(near ωC / far ωC)|', ha='center', fontsize=11.2, color=INK)
    fig.text(.045, .023, 'All clade holdouts   ·   Q1 and Q4 of parent distance   ·   Axes vary by panel'
             '   ·   A flatter trend alone does not establish accuracy.', color=INK, fontsize=9.5)
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, help='Clade holdout predictions.')
    parser.add_argument('output', type=Path, help='Fresh output directory for the source table and PNG.')
    parser.add_argument('--controls', action='store_true', help='Smoke check on PEPC and PGK.')
    args = parser.parse_args()
    from scores import summarize_gene
    panel = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    genes = ['PGK', 'PEPC'] if args.controls else list(panel[panel.status == 'included'].gene)
    raw = pd.DataFrame([row for gene in genes for row in
                        summarize_gene(gene, args.predictions / (gene + '-pred' if args.controls else gene))])
    table = effects(raw)
    args.output.mkdir()
    table.to_csv(args.output / 'paired_effects.tsv', sep='\t', index=False, na_rep='NA', float_format='%.17g')
    plot(table, args.output / 'paired_effects.png')
    print(table.groupby(['baseline', 'candidate'])[['joint_gain', 'complete']].sum())


if __name__ == '__main__':
    main()
