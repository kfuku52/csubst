"""Draw the paired distance and site-model comparisons for the structure report."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from overview import BASES
from summary_tables import PANELS

INK, MUTED, BORDER = '#102F40', '#455D6B', '#CDDBDF'
TEAL, OCHRE = '#006B60', '#A4440C'
LABELS = {'enzymes': '哺乳類の酵素', 'replication': '哺乳類の追加群 1', 'validation': '哺乳類の追加群 2',
          'taxa': '非哺乳類の酵素', 'outside': '非哺乳類の追加群'}
BASE_LABELS = {'empirical_all': 'Urn', 'codon': 'Codon'}


def fonts():
    names = font_manager.get_font_names()
    for regular, bold in [('Hiragino Sans W3', 'Hiragino Sans W6'), ('Noto Sans CJK JP', 'Noto Sans CJK JP'),
                          ('Noto Sans JP', 'Noto Sans JP'), ('Yu Gothic', 'Yu Gothic')]:
        if regular in names and bold in names:
            return regular, bold
    raise RuntimeError('Install a Japanese typeface such as Noto Sans CJK JP.')


def label(fig, x, y, text, *, size=12, color=INK, bold=False, ha='left', numeric=False):
    family = 'DejaVu Sans' if numeric else FONTS[int(bold)]
    fig.text(x, y, text, fontsize=size, color=color, ha=ha, va='center', family=family,
             weight='bold' if bold and (numeric or FONTS[0] == FONTS[1]) else 'normal')


def rule(fig, y, start=.035, stop=.965, color=BORDER, width=.75):
    fig.add_artist(plt.Line2D([start, stop], [y, y], transform=fig.transFigure, color=color, lw=width))


def span(values):
    extent = np.asarray(values)
    if not np.isfinite(extent).all():
        raise ValueError('Plots require nonempty paired samples.')
    left, right = min(extent.min(), 0.), max(extent.max(), 0.)
    margin = max(.0001, .09 * (right - left))
    return left - margin, right + margin


def points(fig, rect, rows, points, title, subtitle, factor=1., limits=None):
    left, bottom, width, height = rect
    label(fig, left + width/2, .797, title, bold=True, ha='center', size=12.5)
    label(fig, left + width/2, .752, subtitle, ha='center', size=10, color=MUTED)
    ax = fig.add_axes(rect)
    if limits is None:
        limits = span([getattr(item, k) * factor for item in points for k in ['low', 'high']])
    ax.set(ylim=(0, 1), xlim=limits)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis='x', labelsize=10, colors=MUTED, pad=7, length=0)
    ax.set_yticks([])
    ax.grid(axis='x', color=BORDER, lw=.7, alpha=.8, zorder=0)
    ax.axvline(0, color=MUTED, lw=1.1)
    ax.spines[:].set_visible(False)
    for i, (y, item) in enumerate(zip(rows, points, strict=True)):
        lo, mid, hi = np.array([item.low, item.gain, item.high]) * factor
        color = TEAL if i % 2 == 0 else OCHRE
        local = (y-bottom) / height
        ax.plot([lo, hi], [local, local], color=color, lw=1.9, solid_capstyle='round')
        ax.plot(mid, local, marker='o' if i % 2 == 0 else 'D', ms=7.5 if i % 2 == 0 else 6.,
                color=color, mec='white', mew=.7, zorder=3)
    return ax


def render(frame, destination, panel_names, site=False):
    dataset = frame.set_index(['panel', 'baseline', 'model', 'control', 'metric']).sort_index()
    if not dataset.index.is_unique:
        raise ValueError('Non-unique comparisons.')
    pairs = [(key, base) for key in panel_names for base in BASES]
    levels = [.70 - (.50 / len(panel_names)) * (i + b) for i in range(len(panel_names)) for b in [.27, .73]]
    fig = plt.figure(figsize=(14.7, 6. + .62 * len(panel_names)), facecolor='white')

    def read(candidate, control='global', outcome='abs_log_ratio'):
        return [dataset.loc[(group, base, candidate, control, outcome), :] for group, base in pairs]

    anchor = read('global', 'raw')
    for group, row in zip(panel_names, anchor[::2], strict=True):
        if any(int(v.valid + v.undefined) != int(row.valid + row.undefined) for v in anchor if v.name[0] == group):
            raise ValueError('Inconsistent panel sizes.')
    if site:
        title = '残基の詰まり具合を加えると、どの予測が改善するか'
        note = '各部位と隣接部位の変わりやすさを使うモデルに、立体構造から求めた詰まり具合を追加'
    else:
        title = '立体構造を使った補正と、枝間距離による ωC の変化'
        note = '各遺伝子で枝間距離を四分位点で区切り、最も近い群と最も遠い群の ωC の比を比較。姉妹枝は除外'
    label(fig, .035, .933, title, size=21.5, bold=True)
    label(fig, .035, .872, note, size=12, color=MUTED)
    label(fig, .036, .772, '対象', bold=True)
    label(fig, .189, .772, 'モデル', bold=True)
    for i, ((key, base), y) in enumerate(zip(pairs, levels, strict=True)):
        if i % 2 == 0:
            center = (y + levels[i+1]) / 2
            label(fig, .036, center+.019, LABELS[key], size=11.7, bold=True)
            total = int(anchor[i].valid + anchor[i].undefined)
            label(fig, .036, center-.026, f'{total} 遺伝子', size=10.5, color=MUTED)
            rule(fig, .70 - .5 * (i//2) / len(panel_names))
        label(fig, .189, y, BASE_LABELS[base], size=11.8, bold=True, numeric=True, color=[TEAL, OCHRE][i%2])
    rule(fig, .20)
    if site:
        specs = [('conditional', 'allocation_gain', '一致する部位', '対数スコアの増分', 1000.),
                 ('pair', 'count_gain', '枝対の一致数', '対数スコアの増分', 1000.),
                 ('pair', 'abs_log_ratio', '近縁・遠縁差', '絶対対数比の減少量', 1.)]
        for j, (mode, metric, first, second, scale) in enumerate(specs):
            estimates = read(mode + '_VAP', mode + '_VA', metric)
            points(fig, [.278 + .242*j, .20, .197, .50], levels, estimates, first, second, scale)
        label(fig, .035, .124, '部位の予測では枝対別の未補正 ωC を固定。右の2列は全配列補正後の枝対モデルを比較。', size=11)
        label(fig, .035, .085, '正の値はスコアの上昇または距離差の減少を示す。スコアは非同義の一致置換1,000件あたり。', size=10.7)
    else:
        table = [anchor, read('contact', 'raw'), anchor, read('combined', 'raw')]
        headings = ['未補正', '接触のみ', '配列全体', '両方']
        label(fig, .413, .797, '近縁・遠縁差の平均', bold=True, ha='center', size=12.5)
        for j, block in enumerate(table):
            x = .294 + j * .078
            label(fig, x, .752, headings[j], ha='center', color=MUTED, size=10)
            for item, y in zip(block, levels, strict=True):
                value = item.before if j == 0 else item.after
                label(fig, x, y, f'{value:.3f}', ha='center', size=11.9, numeric=True)
        first, second = read('combined'), read('capped')
        limits = span([getattr(v, k) for v in first + second for k in ['low', 'high']])
        points(fig, [.587, .20, .155, .50], levels, first, '接触を追加', '各係数に上限を設定', limits=limits)
        points(fig, [.802, .20, .155, .50], levels, second, '上限を統一', '係数の合計に同じ上限', limits=limits)
        label(fig, .035, .124, '近縁・遠縁差は比の自然対数の絶対値。右の2列は配列全体の補正からの減少量で、正の値が差の縮小を示す。', size=11)
        label(fig, .035, .085, '「両方」は接触と配列全体に個別の上限を設定。右端は両係数の合計に上限を適用。', size=10.7)
    label(fig, .035, .045, '点は遺伝子ごとの差の平均。線は遺伝子単位の対応付きブートストラップ95%区間（10,000回）。', size=10.4, color=MUTED)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--panels', nargs='+', choices=PANELS, default=PANELS)
    args = parser.parse_args()
    FONTS = fonts()
    args.out.mkdir()
    source = pd.read_table(args.source)
    for flag, path in [(False, 'distance.png'), (True, 'sites.png')]:
        render(source, args.out / path, args.panels, flag)
