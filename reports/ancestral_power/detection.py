"""Independent threshold calibration and paired, seed-level inference."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiment import CAL, TEST
from model import FOCAL, SCENARIOS

ARMS = ('null', *SCENARIOS)
LEVEL = .05
B = 3000
CUT = int((1.-LEVEL)*(CAL+1))-1
VARIANTS = ('en', 'ordinary', 'combined', 'fixed', 'fixed_combined', 'pair', 'pair_combined')


def read(path):
    t = pd.concat([pd.read_table(f, keep_default_na=False) for f in sorted(path.glob('*.tsv'))],
                  ignore_index=True)
    assert len(t) == 8*CAL + 32*TEST
    assert not t.duplicated(['index', 'k', 'focus', 'method', 'scenario']).any()
    assert np.isfinite(t.select_dtypes('number').to_numpy()).all()
    assert (t[['on', 'os', 'es', *VARIANTS]] > 0.).all().all()
    assert set(t.focus) == set(FOCAL) and set(t.method) == {'codon', 'empirical_all'} and set(t.k) == {2, 3}
    assert set(t.scenario) == set(ARMS)
    assert (t.loc[t['index'] < CAL, 'scenario'] == 'null').all()
    for col in ['true_n', 'true_s', 'nsite', 'on', 'os']:
        assert (t.groupby(['focus', 'k', 'index', 'scenario'])[col].nunique() == 1).all()
    assert t.groupby(['focus', 'k', 'index']).true_s.nunique().eq(1).all()
    t = t.sort_values('index')
    for _, g in t.groupby(['k', 'method', 'focus']):
        np.testing.assert_array_equal(g.loc[g.scenario == 'null', 'index'], np.arange(CAL+TEST))
        val = g[g['index'] >= CAL]
        null = val[val.scenario == 'null']
        np.testing.assert_array_equal(null.fixed, null.ordinary)
        np.testing.assert_array_equal(null.fixed_combined, null.combined)
        for a in SCENARIOS:
            d = val[val.scenario == a]
            np.testing.assert_array_equal(d['index'], np.arange(CAL, CAL+TEST))
            assert (d.true_n.to_numpy() >= null.true_n.to_numpy()).all()
            assert d.nsite.between(0, 3 if a == 'three' else 1).all()
    return t


def draws(rng, count):
    return rng.integers(count, size=(B, count), dtype=np.int32)


def test(cal, data, fit_ids, test_ids):
    # The 1900th order statistic of 1999 null values gives a strict upper
    # tail with probability 100/2000 when the rank is exchangeable and untied.
    cut = np.partition(cal, CUT)[CUT]
    hit = data > cut
    boot = np.empty((B, len(data)))
    for start in range(0, B, 100):
        s = slice(start, start+100)
        thresholds = cal[fit_ids[s]]
        thresholds.partition(CUT, axis=1)
        chosen = data[:, test_ids[s]]
        boot[s] = (chosen > thresholds[:, CUT, None]).mean(axis=2).T
    return cut, hit, boot


def analyse(t):
    rng = np.random.default_rng(71852)
    fitting = draws(rng, CAL)
    testing = draws(rng, TEST)
    rates, contrasts, truth, by_focus = [], [], [], []
    averages = {}
    for (k, method, focus), group in t.groupby(['k', 'method', 'focus']):
        key = dict(k=k, method=method, focus=focus)
        training = group[group['index'] < CAL]
        valid = group[group['index'] >= CAL]
        arms = [valid[valid.scenario == arm] for arm in ARMS]
        null = arms[0].true_n.to_numpy()
        for arm, d in zip(ARMS, arms, strict=True):
            truth.append(dict(**key, scenario=arm, sites=d.nsite.mean(), no_site=(d.nsite == 0).sum(),
                              extra_n=(d.true_n.to_numpy()-null).mean(), no_extra=(d.true_n.to_numpy()==null).sum(),
                              true_n=d.true_n.mean(), true_s=d.true_s.mean(), on=d.on.mean(), os=d.os.mean(),
                              os_lt_one=(d.os < 1.).mean(), beta=d.beta.mean(), robust_beta=d.robust_beta.mean(),
                              ordinary_shift=np.log(d.ordinary/d.fixed).mean(),
                              combined_shift=np.log(d.combined/d.fixed_combined).mean()))
        for alpha in (0., .5):
            def statistic(frame, name):
                return ((frame.on+alpha)*(frame.es+alpha)/((frame[name]+alpha)*(frame.os+alpha))).to_numpy()

            predictions = {}
            for name in VARIANTS if k == 3 else VARIANTS[:5]:
                reference = statistic(training, name)
                values = np.array([statistic(data, name) for data in arms])
                cut, hit, boot = test(reference, values, fitting, testing)
                predictions[name] = (hit, boot)
                for j, arm in enumerate(ARMS):
                    lo, hi = np.quantile(boot[:, j], [.025, .975])
                    rates.append(dict(**key, alpha=alpha, variant=name, scenario=arm, threshold=cut,
                                      n=TEST, detected=hit[j].sum(), rate=hit[j].mean(), lo=lo, hi=hi))
            comparisons = [('ordinary', 'en'), ('combined', 'en'), ('combined', 'ordinary'),
                           ('ordinary', 'fixed'), ('combined', 'fixed_combined')]
            if k == 3:
                comparisons += [('pair', 'ordinary'), ('pair_combined', 'combined')]
            for a, b in comparisons:
                ha, ba = predictions[a]
                hb, bb = predictions[b]
                for j, arm in enumerate(ARMS):
                    diff = ha[j].astype(int)-hb[j].astype(int)
                    bootdiff = ba[:, j]-bb[:, j]
                    lo, hi = np.quantile(bootdiff, [.025, .975])
                    contrasts.append(dict(**key, alpha=alpha, a=a, b=b, scenario=arm, change=diff.mean(),
                                          lo=lo, hi=hi, gained=(diff > 0).sum(), lost=(diff < 0).sum()))
                # Equal weights across the six design cells. Shared seeds and
                # estimated thresholds stay paired across all arms and methods.
                cell = (k, method, alpha, a, b)
                left, right = ha[1:].mean(), hb[1:].mean()
                bootmean = (ba[:, 1:]-bb[:, 1:]).mean(axis=1)
                lo, hi = np.quantile(bootmean, [.025, .975])
                by_focus.append(dict(**key, alpha=alpha, a=a, b=b, rate_a=left, rate_b=right,
                                     change=left-right, lo=lo, hi=hi))
                averages.setdefault(cell, []).append((left, right, bootmean))
    summary = []
    for (k, method, alpha, a, b), parts in averages.items():
        assert len(parts) == 2
        left, right, boot = [np.mean(values, axis=0) for values in zip(*parts, strict=True)]
        lo, hi = np.quantile(boot, [.025, .975])
        summary.append(dict(k=k, method=method, alpha=alpha, a=a, b=b, rate_a=left, rate_b=right,
                            change=left-right, lo=lo, hi=hi))
    return dict(power=rates, differences=contrasts, by_focus=by_focus, design_mean=summary, truth=truth)


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    frames = analyse(read(source))
    output.mkdir(exist_ok=True)
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(output / (name+'.tsv'), sep='\t', mode='x', index=False, float_format='%.10g')
        print(name, len(rows))
