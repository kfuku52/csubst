"""Summarize clade holdouts and paired simulation errors. Resample trees, never pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

METHODS = {'N', 'NS', 'degree', 'WCN', 'shuffle'}
ALL = METHODS | {m + '_moment' for m in METHODS}


def observed(data, thin):
    if thin:
        data['repeat'] = data.fold.str.split('-').str[-1]
    else:
        data['repeat'] = 'all'
    rows = []
    for (name, rep, method), folds in data.groupby(['dataset', 'repeat', 'method']):
        assert len(folds) == folds.fold.nunique() == 15
        assert (folds.branches == 12).all() if thin else (folds.branches >= 30).all()
        f = folds.sum(numeric_only=True)
        assert f.pairs == {'PGK': 1452, 'PEPC': 7605}[name]
        rows.append(dict(dataset=name, train='sparse' if thin else 'full', repeat=rep, method=method,
                         pairs=f.pairs, ocn=f.ocn, ecn=f.ecn, omega=f.ocn / f.ecn * f.ecs / f.ocs,
                         site_loss=f.site_loss / f.n, pair_loss=f.pair_loss / f.ocn))
    result = pd.DataFrame(rows)
    assert set(result.method) == ALL
    assert len(result) == (8 if thin else 1) * 2 * len(ALL)
    return result


def simulated(data, short):
    data[['scenario', 'seed']] = data.dataset.str.split('-', expand=True)
    assert (data.pairs == 276).all()
    assert (data.branches == np.where(data.fold == 'full', 114, 12)).all()
    assert len(data) == (5 if short else 8) * 24 * (len(ALL) + 1)
    assert not data.duplicated(['dataset', 'fold', 'method']).any()
    data['truth'] = data.gen_n / data.null_n
    data['omega'] = data.ocn / data.ecn * data.ecs / data.ocs
    data['error'] = (data.omega - data.truth).abs()
    data['ecn_error'] = (data.ecn / data.null_n - 1.).abs()
    rows = []
    boot = np.random.default_rng(6169).integers(0, 24, size=(10000, 24))
    for (scenario, fold), frame in data.groupby(['scenario', 'fold']):
        assert set(frame.method) == ALL | {'CLI'}
        for col in ['ocn', 'ocs', 'ecs', 'truth']:
            assert (frame.groupby('seed')[col].nunique() == 1).all()
        errors = frame.pivot(index='seed', columns='method', values='error')
        assert len(errors) == 24 and np.isfinite(errors).all().all()
        for method, values in frame.groupby('method'):
            base = 'N_moment' if method.endswith('_moment') else 'N'
            gain = (errors[base] - errors[method]).to_numpy()
            lo, hi = np.quantile(gain[boot].mean(axis=1), [.025, .975])
            rows.append(dict(panel='short' if short else 'original', scenario=scenario, train=fold,
                             method=method, truth=values.truth.mean(), omega=values.omega.mean(),
                             mae=values.error.mean(), ecn_mare=values.ecn_error.mean(),
                             comparator=base, gain=gain.mean(), lo=lo, hi=hi,
                             beta=values.beta.mean()))
    return pd.DataFrame(rows)


def plot(sim, output):
    short = sim[sim.panel == 'short']
    order = ['surface', 'excess', 'common', 'permuted', 'flat']
    labels = ['N varies with exposure', 'N varies + convergence', 'N and S vary together',
              'Rates shuffled', 'Constant rates']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    y = np.arange(len(order))[::-1]
    panels = [('degree', 'Site means', '#18668a'), ('degree_moment', 'With second moments', '#a24727')]
    for ax, (method, title, color) in zip(axes, panels):
        data = short[short.method == method].set_index('scenario').loc[order]
        ax.axvline(0, color='#687783', ls='--', lw=1)
        ax.errorbar(data.gain, y, xerr=[data.gain - data.lo, data.hi - data.gain],
                    fmt='o', color=color, capsize=3, lw=2, markersize=6)
        ax.set(ylim=(-.6, 4.6), yticks=y, yticklabels=labels, title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis='y', color='#edf0f2')
    axes[0].set(xlim=(-.07, 1.03), xticks=[0., .25, .5, .75, 1.])
    axes[1].set(xlim=(-.05, .17), xticks=[-.05, 0., .05, .10, .15])
    fig.suptitle('Reduction in pooled ωC absolute error from adding 8 Å contact counts',
                 fontsize=13, fontweight='bold', y=.97)
    fig.supxlabel('Positive values favor contact counts. Lines show paired 95% bootstrap intervals.',
                  fontsize=10, y=.04)
    fig.subplots_adjust(left=.26, bottom=.22, top=.78, right=.97, wspace=.16)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    work = args.work
    real = pd.concat([observed(pd.read_table(work / f'{name}.tsv'), thin)
                      for name, thin in [('moment', False), ('thin', True)]])
    results, draws = [], []
    for name, short in [('sim_moment', False), ('short', True)]:
        data = pd.read_table(work / f'{name}.tsv')
        results.append(simulated(data, short))
        draws.append(data.pivot(index=['scenario', 'fold', 'seed', 'truth'],
                                columns='method', values='omega').reset_index())
    for out, table in [('real', real), ('sim', pd.concat(results)), ('omega_by_seed', pd.concat(draws))]:
        table.to_csv(work / f'{out}.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    plot(pd.concat(results), work / 'contacts.png')


if __name__ == '__main__':
    main()
