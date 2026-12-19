"""Is the improvement from a contact map larger when contacts actually drive the simulation?"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from distance_profile import bounds, dispersion, log_omega, seed_blocks, weighted_mean
from panel_score import measures

METRICS = ('level', 'contrast', 'profile')


def comparisons(methods):
    for kind in ('contact', 'within_contact'):
        for reference in ('N_moment', 'global', 'sequence', 'shuffle'):
            yield kind, reference
    yield 'global_contact', 'global'
    yield 'global', 'N_moment'
    yield 'global', 'tree'
    yield 'global_all', 'global'
    yield 'global_block', 'global'
    for baseline in ['codon', 'N_moment', 'N_internal']:
        contact = baseline + ':contact'
        if contact in methods:
            for ref in ['constant', 'global', 'sequence', 'shuffle']:
                yield contact, baseline + ':' + ref


def losses(counts, target):
    """Keep each seed's own generating quartiles as the reference for all three errors."""
    m = measures(counts)[..., :2]
    absolute = np.abs(m - m[:, [target]])
    logs = log_omega(counts)
    rms = dispersion(logs, logs[:, [target]])[..., 0]
    return np.concatenate([absolute, rms[..., None]], axis=-1)


def estimate(changes, weights):
    means = weighted_mean(weights, changes)
    for j, metric in enumerate(METRICS):
        valid = np.isfinite(changes[:, j])
        lo, hi = bounds(means[:, j])
        yield dict(metric=metric, valid=valid.sum(), undefined=(~valid).sum(), gain=means[0, j],
                   low=lo, high=hi, wins=(changes[valid, j] > 0).sum(), ties=(changes[valid, j] == 0).sum())


def contrast(methods, blocks, weights):
    error = {arm: losses(cube, methods.index('target')) for arm, cube in blocks.items()}
    for candidate, control in comparisons(methods):
        i, j = methods.index(candidate), methods.index(control)
        delta = {k: v[:, j] - v[:, i] for k, v in error.items()}
        # A positive value means a larger error reduction in the model
        # with the true driver than in its matched random-driver control.
        delta['contact_minus_random'] = delta['contact'] - delta['random']
        for case, pair in delta.items():
            for result in estimate(pair, weights):
                yield dict(scenario=case, candidate=candidate, control=control, **result)


def evaluate(root, out):
    rows = []
    diagnostics = []
    for name, methods, blocks, weights in seed_blocks(root):
        rows.extend(dict(dataset=name, **row) for row in contrast(methods, blocks, weights))
        for case, cube in blocks.items():
            obs = cube[:, methods.index('N_moment'), :, :2]
            n, s = obs.min(axis=1).T
            diagnostics.append(dict(dataset=name, scenario=case, replicates=len(obs),
                                    zero_n=(n == 0.).sum(), zero_s=(s == 0.).sum(),
                                    lt_one_n=(n < 1.).sum(), lt_one_s=(s < 1.).sum(),
                                    median_min_n=np.median(n), median_min_s=np.median(s)))
    out.mkdir()
    for key, values in [('changes', rows), ('support', diagnostics)]:
        pd.DataFrame(values).to_csv(out / (key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.10g')
        print(key, len(values), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.out)
