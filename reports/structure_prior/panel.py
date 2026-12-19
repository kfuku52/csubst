"""Simulate heterogeneous neutral backgrounds and a known excess of matching destinations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'omega_low_count_20261116'))
import epistasis_distance as sim

MULTIPLIERS = np.array([.10, .40, 1., 2.50, 1.])
COUPLING = .20
CONDITIONS = ('flat', 'permuted', 'surface', 'excess')
SEEDS = range(81101, 81125)
REPLICATION = range(92101, 92125)


def background(q, aa, relative_n):
    tilted = q * np.where(aa[:, None] != aa, relative_n, 1.)
    return tilted - np.diag(tilted.sum(axis=1))


def shared_kernel(n):
    """Two conditional N destinations share a uniform quantile with probability COUPLING."""
    prob = n.sum(axis=1)
    upper = (n / prob[:, None]).cumsum(axis=1)
    lower = np.column_stack([np.zeros(len(n)), upper[:, :-1]])
    both = np.minimum(upper[:, None], upper) - np.maximum(lower[:, None], lower)
    return np.maximum(both, 0.).sum(axis=2) * np.outer(prob, prob)


def prepare(work, short=False):
    path, focal, codons, pi, q, aa = sim.setup(work)
    tree = sim.tree.add_numerical_node_labels(sim.ete.PhyloNode(str(path), format=1))
    if short:
        for node in tree.traverse():
            if not sim.ete.is_root(node) and node.name not in focal:
                node.dist *= .1
        path = work / 'short.nwk'
        sim.ete.write_tree(tree, format=1, outfile=str(path))
        tree = sim.tree.add_numerical_node_labels(sim.ete.PhyloNode(str(path), format=1))

    def key(n):
        return int(sim.ete.get_prop(n, 'numerical_label'))
    selected = sorted((n for n in sim.ete.iter_leaves(tree) if n.name in focal), key=key)
    nodes = [(key(n), None if sim.ete.is_root(n) else key(n.up), n.name, n.dist)
             for n in tree.traverse('preorder')]
    tips = {key(n): n.name for n in sim.ete.iter_leaves(tree)}
    table = pd.read_table(Path(__file__).with_name('PEPC.tsv'))
    areas = table.area.to_numpy()
    classes = np.searchsorted(np.nanquantile(areas, [.25, .5, .75]), areas)
    classes[np.isnan(areas)] = 4
    generators = [background(q, aa, x) for x in MULTIPLIERS]
    if short:
        generators.extend(q * x for x in MULTIPLIERS)
    trans = {d: np.stack([expm(m * d) for m in generators]) for *_, d in nodes if d is not None}
    kernels = []
    for transition in trans[sim.TERMINAL_LENGTH]:
        n, s = sim.feature_kernel(transition, aa)
        kernels.append(np.stack([n @ n.T, s @ s.T, shared_kernel(n)]))
    truth = []
    for a, b in combinations(selected, 2):
        d = sim.ete.get_distance(a.up, b.up) if a.up is not b.up else 0.
        joint = np.stack([pi[:, None] * expm(m * d) for m in generators])
        expected = (joint[:, None] * kernels).sum(axis=(2, 3))
        truth.append((key(a), key(b), expected))
    return path, focal, codons, pi, aa, nodes, tips, classes, trans, truth


def simulate(inputs, root, condition, seed):
    path, focal, codons, pi, aa, nodes, tips, classes, trans, truth = inputs
    rng = np.random.default_rng(seed)
    if condition == 'permuted':
        classes = np.random.default_rng(seed + 200000).permutation(classes)
    if condition == 'flat':
        classes = np.full_like(classes, 4)
    if condition == 'common':
        classes = classes + len(MULTIPLIERS)
    sites = len(classes)
    active = rng.random(sites) < COUPLING
    common = rng.random(sites)
    states = {}
    order = np.argsort(aa, kind='stable')
    for i, parent, name, d in nodes:
        if parent is None:
            states[i] = rng.choice(len(pi), size=sites, p=pi)
            continue
        source = states[parent]
        p = trans[d][classes, source]
        states[i] = sim.sample_states(p, rng.random(sites))
        if condition == 'excess' and name in focal:
            mask = active & (aa[source] != aa[states[i]])
            weights = p[mask][:, order] * (aa[order] != aa[source[mask], None])
            states[i][mask] = order[sim.sample_states(weights, common[mask])]
    root.mkdir()
    sim.write_fasta({name: ''.join(codons[states[i]]) for i, name in tips.items()}, root / 'tips.fa')
    rows = []
    for a, b, expected in truth:
        n, s, shared = np.bincount(classes, minlength=len(expected)) @ expected
        gen = n + COUPLING * (shared - n) if condition == 'excess' else n
        rows.append([a, b, n, s, gen])
    pd.DataFrame(rows, columns=['branch_id_1', 'branch_id_2', 'null_n', 'null_s', 'gen_n']).to_csv(
        root / 'truth.tsv', sep='\t', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', type=int, default=len(SEEDS))
    parser.add_argument('--short', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    inputs = prepare(work, args.short)
    seeds = REPLICATION if args.short else SEEDS
    conditions = (*CONDITIONS, 'common') if args.short else CONDITIONS

    def run(job):
        condition, seed = job
        root = work / f'{condition}-{seed}'
        simulate(inputs, root, condition, seed)
        sim.run_cli(root, 'search.log', ['search', '--alignment_file', 'tips.fa', '--rooted_tree_file', inputs[0],
                    '--threads', 1, '--blas_threads', 1, '--random_seed', seed, *sim.SEARCH,
                    '--iqtree_model', 'ECMK07+F', '--iqtree_outdir', 'iqtree', '--outdir', 'pairs',
                    '--drop_invariant_tip_sites', 'no', '--expectation_method', 'urn', '--asrv', 'empirical_all'])
        print('Completed', root.name, flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, [(c, seed) for seed in seeds[:args.seeds] for c in conditions]))


if __name__ == '__main__':
    main()
