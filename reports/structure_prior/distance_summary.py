"""Summarize parent-distance contrasts on matched real-data branch pairs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit


def continuous(distance, obs_n, obs_s, exp_n, exp_s):
    """Descriptive log N/S slope with the ratio of expected counts as offset."""
    offset = np.log(exp_n / exp_s)
    x = distance - distance.mean()
    total = obs_n + obs_s

    def score(coef):
        residual = obs_n - total * expit(offset + coef[0] + coef[1] * x)
        return np.array([residual.sum(), residual @ x]) / total.sum()

    fit = root(score, [np.log(obs_n.sum() / exp_n.sum() * exp_s.sum() / obs_s.sum()), 0.])
    np.testing.assert_allclose(score(fit.x), 0., atol=1e-10)
    return fit.x[1]


def contrast(data, method, band, profile=False):
    d = data.dist_bl.to_numpy()
    obs_n, obs_s, exp_n, exp_s = (data[c].to_numpy() for c in (
        'OCNany2spe', 'OCSany2spe', method, 'codon_ECS' if method == 'codon' else 'ECS'))
    assert (exp_n > 0).all() and (exp_s > 0).all()
    totals = np.array([np.bincount(band, weights=c, minlength=4) for c in (obs_n, obs_s, exp_n, exp_s)])
    assert (totals > 0).all()
    n, s, en, es = totals
    w = (n / en) / (s / es)
    stats = dict(method=method, pairs=len(d), q1=w[0], q2=w[1], q3=w[2], q4=w[3],
                 ratio=w[0] / w[3], log_sd=np.log(w).std(ddof=1))
    bands = []
    if profile:
        stats['slope'] = continuous(d, obs_n, obs_s, exp_n, exp_s)
        for i in range(4):
            dist = d[band == i]
            bands.append(dict(method=method, quartile=i + 1, pairs=len(dist), low=dist.min(), high=dist.max(),
                              mean=dist.mean(), ocn=n[i], ocs=s[i], ecn=en[i], ecs=es[i], omega=w[i]))
    return stats, bands


def quartiles(data):
    # Use the same band for every occurrence of a given distance.
    return np.searchsorted(data.dist_bl.quantile([.25, .50, .75]).to_numpy(), data.dist_bl, side='left')


def summarize(work):
    stats, profiles, deletion = [], [], []
    for dataset in ['PEPC', 'PGK']:
        data = pd.read_table(work / f'{dataset}-all.tsv')
        methods = list(data.loc[:, 'codon':].columns)
        for subset, frame in [('all', data), ('terminal', data[data.terminal]),
                              ('positive_distance', data[data.dist_bl > 0])]:
            band = quartiles(frame)
            for method in methods:
                metrics, rows = contrast(frame, method, band, profile=True)
                stats.append(dict(dataset=dataset, subset=subset, **metrics))
                if subset == 'all':
                    profiles.extend(dict(dataset=dataset, **row) for row in rows)
        band = quartiles(data)
        for block in np.union1d(data.subtree_a, data.subtree_b):
            keep = (data.subtree_a != block) & (data.subtree_b != block)
            for method in ['N', 'degree', 'WCN', 'N_moment', 'degree_moment', 'WCN_moment']:
                metrics, _ = contrast(data[keep], method, band[keep])
                deletion.append(dict(dataset=dataset, omitted=block, **metrics))
        for rep in range(8):
            sparse = pd.read_table(work / f'{dataset}-{rep}.tsv')
            common = ['branch_id_1', 'branch_id_2', 'dist_bl', 'OCNany2spe', 'OCSany2spe', 'ECS']
            pd.testing.assert_frame_equal(data[common], sparse[common])
            for method in sparse.loc[:, 'N':].columns:
                metrics, _ = contrast(sparse, method, band, profile=True)
                stats.append(dict(dataset=dataset, subset=f'sparse_{rep}', **metrics))
    return pd.DataFrame(stats), pd.DataFrame(profiles), pd.DataFrame(deletion)


def plot(stats, path):
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.2), sharex=True)
    colors = ['#283f56', '#ce5b21', '#037e79']
    methods = ['N', 'degree', 'WCN']
    labels = ['N only', 'N + contacts', 'N + WCN']
    for col, dataset in enumerate(['PEPC', 'PGK']):
        selected = stats[(stats.dataset == dataset) & (stats.subset == 'all')].set_index('method')
        w = selected.loc[methods, ['q1', 'q2', 'q3', 'q4']].to_numpy()
        for y, color, label, marker in zip(w, colors, labels, ['o', 's', '^']):
            axes[0, col].plot(range(4), y, marker=marker, color=color, label=label, lw=1.8, ms=6)
        axes[0, col].set_title(f'{dataset}   ·   {int(selected.at["N", "pairs"]):,} pairs', pad=10)
        for i, (y, color) in enumerate(zip(w[1:], colors[1:])):
            axes[1, col].bar(np.arange(4) + (i - .5) * .34, 100 * (y / w[0] - 1), color=color, width=.32)
        for ax in axes[:, col]:
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#b4c0cb')
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e4e8ee')
            ax.tick_params(length=0, pad=5)
        axes[0, col].set_ylim(1.10, 2.70)
        axes[1, col].set_ylim(0., 2.)
        axes[1, col].set_xticks(range(4), ['Q1 near', 'Q2', 'Q3', 'Q4 far'])
        axes[1, col].set_xlabel('Parent distance quartile', labelpad=8)
    axes[0, 0].set_ylabel('Pooled ωC', labelpad=12)
    axes[1, 0].set_ylabel('Change from N only (%)', labelpad=12)
    fig.suptitle('Structure weighting and the distance trend in ωC', fontsize=15, weight='bold', y=.98)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc='upper center',
               bbox_to_anchor=(.5, .93), frameon=False)
    fig.subplots_adjust(left=.10, right=.97, top=.79, bottom=.12, hspace=.17, wspace=.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    work = parser.parse_args().work
    stats, profile, deletion = summarize(work)
    for name, table in [('summary', stats), ('quartiles', profile), ('deletions', deletion)]:
        table.to_csv(work / f'distance_{name}.tsv', sep='\t', float_format='%.12g', index=False)
    plot(stats, work / 'distance.png')


if __name__ == '__main__':
    main()
