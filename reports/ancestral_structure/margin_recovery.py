"""Test branch-balanced estimates on the matched rate-model reconstructions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from branch_margins import redistribute
from evaluate_margins import BASES, TERMS, TESTS
from evaluate_shrink_refits import ARMS, FIRST, FITS, N, evaluate, metrics, settings, validate
from evaluate_matched import estimate, verify_single
from scores import log_change

COMPARISONS = [(model, control) for model, control in TESTS if 'contact' not in model + control]


def apply(data):
    n, s, target = data['obs_n'], data['obs_s'], data['truth']
    groups = np.zeros(len(n), dtype=int)
    old = {(row['baseline'], row['distance'], row['model']): row for row in estimate(data)}
    for label in BASES:
        syn = data['codon_ecs' if label == 'codon' else 'ecs']
        inputs = {'raw': data[label], 'global': data[label + '/global']}
        inputs.update({term: data[label + '/pair_' + term] for term in TERMS})
        output, audit = redistribute(data['pairs'], groups, inputs)
        residual = max(d['max_residual'] for d in audit.values())
        for order, distance in [('inferred', data['distance']), ('true', target[:, 0])]:
            band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)
            levels = {}
            for key, e in output.items():
                result = metrics(n, s, e, syn, target, band)
                result['count_gain'] = log_change(n, e, inputs['raw']) - (e - inputs['raw']).sum()
                result['mass'] = n.sum()
                if key in inputs:
                    previous = old[label, order, 'pair_' + key if key in TERMS else key]
                    np.testing.assert_allclose(list(result.values()), [previous[k] for k in result],
                                               rtol=1.e-10, atol=1.e-12, equal_nan=True)
                levels[key] = result['level']
                yield dict(baseline=label, model=key, distance=order, max_residual=residual, **result)
            # The complete focal set is one fold in the reconstruction experiment.
            for key, value in levels.items():
                anchor = 'raw' if key.startswith(('fold_', 'raw_')) or key == 'raw' else 'global'
                np.testing.assert_allclose(value, levels[anchor], rtol=1.e-12, atol=1.e-12, equal_nan=True)


def collect(folder, earlier, available):
    config = settings()
    if json.loads((folder / 'panel.json').read_text()) != config:
        raise ValueError('Unexpected matched experiment version or settings.')
    for name, start in FIRST.items():
        for seed in range(start, start + N):
            focal = {}
            for arm in ARMS:
                before = None
                for fit in FITS:
                    file = folder / name / f'{fit}-{seed}-{arm}.npz'
                    if available and not file.is_file():
                        continue
                    with np.load(file, allow_pickle=False) as record:
                        data = {k: record[k] for k in record}
                    validate(data, config['source'], fit, arm, seed)
                    if fit == 'single':
                        verify_single(data, earlier / name, seed, arm)
                    if before is not None:
                        for key in ['alignment', 'focal', 'pairs', 'truth', 'actual', 'keep']:
                            np.testing.assert_array_equal(data[key], before[key])
                    before = data
                    focal[arm] = str(data['focal'])
                    for row in apply(data):
                        yield dict(dataset=name, fit=fit, seed=seed, arm=arm, **row)
            if 'signal' in focal and 'drift' in focal and focal['signal'] != focal['drift']:
                raise ValueError('Changed focal tips.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('matched', type=Path)
    cli.add_argument('earlier', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path)
    mode.add_argument('--audit-available', action='store_true')
    args = cli.parse_args()
    table = pd.DataFrame(collect(args.matched, args.earlier, args.audit_available))
    print(len(table), 'profiles checked. Maximum branch margin error', table.max_residual.max(), flush=True)
    if args.out:
        evaluate(table, args.out, tests=COMPARISONS, params=[], scores=['count_gain'])
