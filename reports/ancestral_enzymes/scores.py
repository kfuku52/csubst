"""Paired changes in proper scores and descriptive distance contrasts across enzymes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from holdouts import BASES, MODELS

HERE = Path(__file__).resolve().parent
CONTRASTS = [(k, 'none') for k in MODELS] + [
    ('global+contact', 'global'), ('global+sequence', 'global'), ('tree+contact', 'tree'),
    ('global+contact', 'global+sequence'), ('contact', 'global'), ('contact', 'sequence'),
    ('contact', 'shuffle'), ('global', 'tree')]


def log_change(y, estimate, baseline):
    """The contribution of a zero observation is zero, including when both means vanish."""
    positive = y > 0
    if np.any((estimate[positive] <= 0) | (baseline[positive] <= 0)):
        return np.nan
    return y[positive] @ np.log(estimate[positive] / baseline[positive])


def score(data, band, base, model):
    key = base if model == 'none' else f'{base}:{model}'
    n, s, e, original, syn = (data[c].to_numpy() for c in
                              ['OCNany2spe', 'OCSany2spe', key, base,
                               'codon_ECS' if base == 'codon' else 'ECSany2spe'])
    if any((v < 0).any() or not np.isfinite(v).all() for v in (n, s, e, original, syn)):
        raise ValueError('Non-finite or negative count.')
    total = n.sum()
    a, b, c, d = [np.bincount(band, weights=v, minlength=4) for v in [n, s, e, syn]]
    w = np.divide(a * d, b * c, out=np.full(4, np.nan), where=(b > 0) & (c > 0) & (d > 0))
    ratio = w[0] / w[-1] if w[-1] > 0 else np.nan
    change = log_change(n, e, original)
    count = (change - (e - original).sum()) / total if total else np.nan
    odds = ((change - log_change(n + s, e + syn, original + syn)) / total
            if total and not np.any((syn == 0) & (s > 0)) else np.nan)
    allocation = data[key + ':allocation'].to_numpy().sum() if model != 'none' else 0.
    return dict(baseline=base, model=model, pairs=len(n), observed_n=total, observed_s=s.sum(),
                expected_n=e.sum(), expected_s=syn.sum(), zero_n=(e == 0).sum(), zero_s=(syn == 0).sum(),
                impossible_n=((n > 0) & (e == 0)).sum(), impossible_s=((s > 0) & (syn == 0)).sum(),
                q1=w[0], q2=w[1], q3=w[2], q4=w[3], ratio=ratio,
                abs_log_ratio=abs(np.log(ratio)) if ratio > 0 else np.nan, count_gain=count, odds_gain=odds,
                allocation_gain=allocation / total if total else np.nan)


def summarize_gene(name, root):
    cb = pd.read_table(root / 'heldout.tsv.gz')
    if cb.duplicated(['branch_id_1', 'branch_id_2']).any():
        raise ValueError(f'Duplicate pair in {name}')
    cb['empirical_all'] = cb.ECNany2spe
    result = []
    for subset, frame in [('all', cb), ('terminal', cb[cb.terminal])]:
        band = np.searchsorted(frame.dist_bl.quantile([.25, .50, .75]).to_numpy(), frame.dist_bl)
        for base in [*BASES, 'empirical_all']:
            for model in (['none'] if base == 'empirical_all' else ['none', *MODELS]):
                stats = score(frame, band, base, model)
                result.append(dict(dataset=name, subset=subset, **stats))
    return result


def paired(frame, draws=10000, *, contrasts=CONTRASTS, baselines=BASES):
    genes = sorted(frame.dataset.unique())
    rng = np.random.default_rng(91183)
    samples = rng.integers(len(genes), size=(draws, len(genes)))
    for (subset, base), group in frame[frame.baseline.isin(baselines)].groupby(['subset', 'baseline']):
        by_model = {m: g.set_index('dataset').loc[genes] for m, g in group.groupby('model')}
        for candidate, control in contrasts:
            a, b = by_model[candidate], by_model[control]
            np.testing.assert_array_equal(a.observed_n, b.observed_n)
            for metric in ['count_gain', 'allocation_gain', 'odds_gain', 'abs_log_ratio']:
                delta = (a[metric] - b[metric]).to_numpy()
                if metric == 'abs_log_ratio':
                    delta = -delta
                valid = np.isfinite(delta)
                count = valid.sum()
                if count:
                    total = np.where(valid, delta, 0.)[samples].sum(axis=1)
                    size = valid[samples].sum(axis=1)
                    lo, hi = np.quantile(total[size > 0] / size[size > 0], [.025, .975])
                    values = delta[valid]
                    mean, median = values.mean(), np.median(values)
                    weighted = np.average(values, weights=a.observed_n.to_numpy()[valid])
                else:
                    lo = hi = mean = median = weighted = np.nan
                yield dict(subset=subset, baseline=base, candidate=candidate, control=control, metric=metric,
                           genes=count, undefined=len(genes) - count, wins=(delta > 0).sum(),
                           ties=(delta == 0).sum(), mean=mean, low=lo, high=hi, median=median, weighted=weighted)


def summarize(work, out):
    manifest = pd.read_table(HERE / 'manifest.tsv')
    genes = manifest[manifest.status == 'included'].gene
    frame = pd.DataFrame([row for gene in genes for row in summarize_gene(gene, work / gene)])
    summary = pd.DataFrame(paired(frame))
    out.mkdir()
    frame.to_csv(out / 'genes.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    summary.to_csv(out / 'contrasts.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    primary = summary[(summary.subset == 'all') & (summary.baseline == 'N') &
                      (summary.candidate == 'global+contact') & (summary.control == 'global')]
    print(primary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    summarize(args.work, args.out)
