"""Measure the value of structural information given the generating ancestral states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from coupling import MAPS, allocation_gain, calibrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from generator import COUPLING, DECAY, FOCAL, MULTIPLIERS, build_inputs, prepare, shared_kernel, sim, simulate
from calibration import neighborhood_maps

SEEDS = {'PEPC': 410001, 'PGK': 420001}
SCENARIOS = ('rates', 'contact', 'random', 'drift', 'signal', 'contact_signal')


def kernels(sc):
    values = []
    for t in sc.transition[sim.TERMINAL_LENGTH][:len(MULTIPLIERS)]:
        n, s = sim.feature_kernel(t, sc.aa)
        mass = n.sum(axis=1)
        base = n @ n.T
        common = np.minimum(n[:, None] * mass[None, :, None], n[None] * mass[:, None, None]).sum(axis=-1)
        shared = shared_kernel(n)
        if np.any(shared > common + 1.e-14):
            raise AssertionError('Shared quantile exceeds maximum equality.')
        # A common quantile can also yield less agreement than independence.
        values.append([base, s @ s.T, np.maximum(common - base, 0.), shared - base])
    return np.array(values)


def sample_states(sc, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
    states = np.empty((len(sc.nodes), len(sc.classes)), dtype=np.int16)
    for i, parent, d in sc.nodes:
        if parent is None:
            states[i] = rng.choice(len(sc.pi), size=len(sc.classes), p=sc.pi)
        else:
            p = sc.transition[d][sc.classes, states[parent]]
            states[i] = sim.sample_states(p, rng.random(len(sc.classes)))
    return states


def agreements(equal, graphs, mapped):
    size = equal.shape[1]
    keep = np.diff(graphs['contact'].indptr) > 0
    out = {}
    for name, graph in graphs.items():
        degree = np.diff(graph.indptr)
        out[name] = (graph @ equal.T).T / np.maximum(1, degree)
    out['constant'] = np.broadcast_to(keep, equal.shape)
    out['global'] = ((equal.sum(axis=1, keepdims=True) - equal) / (size - 1)) * keep
    # The random-driver law averages all nonlocal mapped positions, whereas
    # the shuffled predictor uses one fixed map with the true degree sequence.
    observed = np.zeros(size, dtype=bool)
    observed[mapped] = True
    local = np.clip(np.arange(size)[:, None] + np.arange(-2, 3), 0, size - 1)
    valid = observed[local] & (local == np.arange(size)[:, None] + np.arange(-2, 3))
    count = len(mapped) - valid.sum(axis=1)
    total = equal[:, mapped].sum(axis=1, keepdims=True)
    nearby = (equal[:, local] * valid).sum(axis=-1)
    out['all_random'] = ((total - nearby) / np.maximum(count, 1)) * keep
    return out


def conditional(sc, states, kernels, graphs, mapped):
    parents = dict((node, p) for node, p, _ in sc.nodes)
    a, b = np.stack([states[[parents[i] for i in row]] for row in sc.pairs.T])
    maps = agreements(sc.aa[a] == sc.aa[b], graphs, mapped)
    base, s, gap, quantile = [k[sc.classes, a, b] for k in kernels.transpose(1, 0, 2, 3)]
    return maps, base, s, gap, quantile


def evaluate(pred, null, generating, base, band):
    def log_total(n, e):
        return np.log(n.sum() / e.sum())

    def contrast(n, e):
        return log_total(n[band == 0], e[band == 0]) - log_total(n[band == 3], e[band == 3])

    predicted = pred.sum(axis=1)
    background = null.sum(axis=1)
    reference = base.sum(axis=1)
    # Expected score on the background is maximized by the true conditional null.
    gain = (background @ np.log(predicted / reference) - (predicted - reference).sum()) / background.sum()
    allocation = allocation_gain(null, base, pred).sum() / background.sum()
    error = log_total(background, predicted)
    log_ratio_error = contrast(background, predicted)
    return dict(count_gain=gain, allocation_gain=allocation, site_gain=gain + allocation,
                log_error=error, contrast_error=log_ratio_error, abs_log_error=abs(error),
                abs_contrast_error=abs(log_ratio_error), target=log_total(generating, null),
                estimate=log_total(generating, pred), target_contrast=contrast(generating, null),
                estimate_contrast=contrast(generating, pred))


def trial(sc, name, seed, kernel, graphs, mapped, train_d):
    states = sample_states(sc, seed)
    if seed == SEEDS[name]:
        tips, _ = simulate(sc, 'rates', seed)
        for i in tips:
            np.testing.assert_array_equal(states[i], tips[i])
    maps, base, s, gap, quantile = conditional(sc, states, kernel, graphs, mapped)
    if seed == SEEDS[name]:
        for label, key in [('contact', 'contact'), ('random', 'all_random')]:
            left, right = sc.pairs[0]
            parents = {i: p for i, p, _ in sc.nodes}
            same = sc.aa[states[parents[left]]] == sc.aa[states[parents[right]]]
            direct = [same[opts].mean() if len(opts) else 0. for opts in sc.neighbors[label]]
            np.testing.assert_allclose(maps[key][0], direct)
    d = sc.truth['rates'][:, 0]
    band = np.searchsorted(np.quantile(d, [.25, .5, .75]), d)
    train = ~sc.test
    drift = COUPLING * np.exp(-DECAY * d[:, None]) * quantile[sc.test]
    rows = []
    for setting in SCENARIOS:
        background = base
        if setting in ('contact', 'contact_signal'):
            background = base + COUPLING * maps['contact'] * quantile
        if setting == 'random':
            background = base + COUPLING * maps['all_random'] * quantile
        null = background[sc.test]
        generating = null
        if setting in ('drift', 'signal', 'contact_signal'):
            generating = null + drift
        if setting == 'drift':
            null = generating
        # For drift use the true background distances for the training pairs too.
        train_n = background.sum(axis=1)
        if setting == 'drift':
            train_n[train] += COUPLING * np.exp(-DECAY * train_d) * quantile[train].sum(axis=1)
        syn = s.sum(axis=1)
        scale, coefficients = calibrate(base, gap, maps, train, (train_n, syn, syn))
        reference = base[sc.test]
        for method in ['none', 'intercept', *MAPS, 'ceiling']:
            beta = 0.
            if method == 'ceiling':
                new = null
            elif method == 'none':
                new = reference
            elif method == 'intercept':
                new = reference * scale
            else:
                beta = coefficients[method].value
                new = reference + beta * gap[sc.test] * maps[method][sc.test]
            stats = evaluate(new, null, generating, reference, band)
            rows.append(dict(dataset=name, seed=seed, scenario=setting, method=method,
                             beta=beta, scale=scale, **stats))
    return rows


def block(job):
    tmp, name, seeds = job
    sc = prepare(tmp, name)
    tree = sim.tree.add_numerical_node_labels(sim.ete.PhyloNode(str(sc.tree), format=1))
    nodes = {int(sim.ete.get_prop(tip, 'numerical_label')): tip for tip in sim.ete.iter_leaves(tree)}
    train_d = np.array([sim.tree.parent_distance(nodes[a], nodes[b]) for a, b in sc.pairs[~sc.test]])
    kernel = kernels(sc)
    graphs = neighborhood_maps(len(sc.classes), sc.edges)
    mapped = np.unique(sc.edges[['site_a', 'site_b']].to_numpy()) - 1
    return [row for seed in seeds for row in trial(sc, name, int(seed), kernel, graphs, mapped, train_d)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--seeds', type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 64 or args.jobs < 1:
        parser.error('Use 1 to 64 seeds with a positive number of workers.')
    args.work.mkdir()
    with TemporaryDirectory() as name:
        tmp = Path(name)
        jobs = []
        for dataset in FOCAL:
            build_inputs(tmp, dataset)
            seeds = SEEDS[dataset] + np.arange(args.seeds)
            jobs.extend((tmp, dataset, group) for group in np.array_split(seeds, min(args.jobs, len(seeds))))
        with ProcessPoolExecutor(args.jobs) as pool:
            raw = pd.DataFrame([row for batch in pool.map(block, jobs) for row in batch])
    assert np.isfinite(raw.select_dtypes(include='number')).all().all()
    raw.to_csv(args.work / 'replicates.tsv', sep='\t', index=False, float_format='%.12g')
    summary = raw.drop(columns='seed').groupby(['dataset', 'scenario', 'method'], sort=False).mean()
    summary.to_csv(args.work / 'oracle.tsv', sep='\t', float_format='%.10g')
    print(summary.xs('contact', level='scenario')[['beta', 'count_gain', 'allocation_gain', 'abs_log_error']])


if __name__ == '__main__':
    main()
