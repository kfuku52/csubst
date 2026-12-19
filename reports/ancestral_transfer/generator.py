"""Paired synthetic controls on the two bundled tree scaffolds. See PROTOCOL.md."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_neighborhood'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'structure_prior'))
from calibration import neighborhood_maps
from panel import COUPLING, MULTIPLIERS, background, shared_kernel, sim

HERE = Path(__file__).resolve().parent
SCENARIOS = ('flat', 'rates', 'common', 'contact', 'random', 'drift',
             'signal', 'contact_signal', 'contact_uniform')
FOCAL = {'PEPC': 24, 'PGK': 12}
DECAY = 4.


def key(node):
    return int(sim.ete.get_prop(node, 'numerical_label'))


def build_inputs(work, name):
    source = sim.prepare(work, name)
    root = sim.ete.PhyloNode(str(source / f'{name}.tree.nwk'), format=1)
    for n in sim.ete.iter_leaves(root):
        if not sim.ete.is_root(n.up):
            n.dist = sim.TERMINAL_LENGTH
    sim.ete.write_tree(root, format=1, outfile=str(work / name / 'tree.nwk'))


def model(report):
    codons = sim.get_pyvolve_codon_order()
    params = sim.parser_iqtree.read_iqtree(dict(path_iqtree_iqtree=str(report), codon_orders=codons,
                                               float_type=np.float64))
    assert params['substitution_model'].split('+')[0] == 'ECMK07'
    pi = params['equilibrium_frequency']
    pi = pi / pi.sum()
    exch = sim.parser_misc.read_exchangeability_matrix('substitution_matrix/ECMunrest.dat', codons)
    q = sim.parser_misc.exchangeability2Q(exch, pi)
    code = {codon: aa for aa, codon in sim.genetic_code.get_codon_table(1)}
    aa = np.unique([code[c] for c in codons], return_inverse=True)[1]
    generators = [background(q, aa, x) for x in MULTIPLIERS] + [q * x for x in MULTIPLIERS]
    return codons, pi, aa, generators


def site_classes(name):
    info = pd.read_table(HERE.parent / 'structure_prior' / f'{name}.tsv')
    ranking = info.area if name == 'PEPC' else -info.wcn
    np.testing.assert_array_equal(info.site, np.arange(1, len(info) + 1))
    classes = np.searchsorted(np.nanquantile(ranking, [.25, .5, .75]), ranking)
    classes[ranking.isna()] = len(MULTIPLIERS) - 1
    return classes


def drivers(edges, sites):
    graph = neighborhood_maps(sites, edges)['contact']
    mapped = np.unique(edges[['site_a', 'site_b']].to_numpy()) - 1
    actual, control = [], []
    for i in range(sites):
        choices = graph.indices[graph.indptr[i]:graph.indptr[i+1]]
        actual.append(choices)
        control.append(mapped[abs(mapped - i) > 2] if choices.size else choices)
    return {'contact': actual, 'random': control}


def driver_weights(classes, neighbors):
    """Total expected number of directed target-class to driver-class assignments."""
    k = len(MULTIPLIERS)
    out = np.zeros((k, k))
    for c, choices in zip(classes, neighbors, strict=True):
        if len(choices):
            out[c] += np.bincount(classes[choices], minlength=k) / len(choices)
    return out


def kernel_means(pi, q, aa, terminal, d):
    """Sum each terminal match kernel against the parental equilibrium joint law.

    Diagonalize the reversible generator once for all parental distances.
    """
    n, s = sim.feature_kernel(terminal, aa)
    kernels = np.stack([n @ n.T, s @ s.T, shared_kernel(n), aa[:, None] == aa])
    root = np.sqrt(pi)
    symmetric = root[:, None] * q / root
    np.testing.assert_allclose(symmetric, symmetric.T, atol=1.e-13)
    values, vectors = np.linalg.eigh(symmetric)
    weighted = root[:, None] * vectors
    coefficients = np.einsum('ik,aij,jk->ka', weighted, kernels, weighted, optimize=True)
    return np.exp(d[:, None] * values) @ coefficients


def exact_means(pi, generators, aa, terminal, d, classes, neighbors):
    values = np.stack([kernel_means(pi, q, aa, t, d)
                       for q, t in zip(generators, terminal, strict=True)], axis=1)
    k = len(MULTIPLIERS)
    histogram = np.bincount(classes, minlength=k)
    means = values[:, :k].transpose(0, 2, 1) @ histogram
    n, s, shared, _ = means.T
    null = dict.fromkeys(SCENARIOS, n)
    syn = dict.fromkeys(SCENARIOS, s)
    null['flat'], syn['flat'] = values[:, k-1, :2].T
    null['flat'] = null['flat'] * len(classes)
    syn['flat'] = syn['flat'] * len(classes)
    common = values[:, k:].transpose(0, 2, 1) @ histogram
    null['common'], syn['common'] = common[:, :2].T
    differences = values[:, :k, 2] - values[:, :k, 0]
    equal = values[:, :k, 3]
    for label, choices in neighbors.items():
        weights = driver_weights(classes, choices)
        null[label] = n + COUPLING * np.einsum('bi,ij,bj->b', differences, weights, equal)
    null['contact_signal'] = null['contact_uniform'] = null['contact']
    drift = COUPLING * (shared - n) * np.exp(-DECAY * d)
    null['drift'] = n + drift
    gen = null.copy()
    gen['signal'] = null['drift']
    gen['contact_signal'] = null['contact'] + drift
    gen['contact_uniform'] = null['contact'] + COUPLING * (shared - n)
    return {label: np.column_stack((d, null[label], syn[label], gen[label])) for label in SCENARIOS}


@dataclass
class Scaffold:
    tree: Path
    codons: np.ndarray
    pi: np.ndarray
    aa: np.ndarray
    nodes: list
    tips: dict
    focal: np.ndarray
    pairs: np.ndarray
    test: np.ndarray
    classes: np.ndarray
    edges: pd.DataFrame
    neighbors: dict
    transition: dict
    truth: dict


def prepare(work, name):
    path = work / name / 'tree.nwk'
    root = sim.tree.add_numerical_node_labels(sim.ete.PhyloNode(str(path), format=1))
    leaves = list(sim.ete.iter_leaves(root))
    selected = [key(t) for t in leaves if not sim.ete.is_root(t.up)]
    focus = np.sort(np.array(selected)[np.linspace(0, len(selected) - 1, FOCAL[name], dtype=int)])
    train = np.setdiff1d(selected, focus)
    pairs = np.array([*combinations(train, 2), *combinations(focus, 2)])
    test = np.isin(pairs, focus).all(axis=1)
    assert not np.isin(pairs[~test], focus).any()
    tips = {key(t): t.name for t in leaves}
    by_id = {key(t): t for t in leaves}
    nodes = [(key(n), None if sim.ete.is_root(n) else key(n.up), n.dist)
             for n in root.traverse('preorder')]
    d = np.array([sim.tree.parent_distance(by_id[a], by_id[b]) for a, b in pairs[test]])
    codons, pi, aa, generators = model(path.parent / 'inputs' / f'{name}.alignment.fa.iqtree')
    trans = {d: np.stack([expm(q * d) for q in generators])
             for d in {d for i, parent, d in nodes if parent is not None}}
    classes = site_classes(name)
    edges = pd.read_table(HERE.parent / 'ancestral_neighborhood' / f'{name}.contacts.tsv')
    neighbors = drivers(edges, len(classes))
    truth = exact_means(pi, generators, aa, trans[sim.TERMINAL_LENGTH], d, classes, neighbors)
    return Scaffold(path, codons, pi, aa, nodes, tips, focus, pairs, test, classes, edges, neighbors, trans, truth)


def couple(p, source, dest, aa, order, mask, uniform):
    """Condition the new destination on the N-event indicator from the initial draw."""
    select = mask & (aa[source] != aa[dest])
    weights = p[select][:, order] * (aa[order] != aa[source[select], None])
    dest[select] = order[sim.sample_states(weights, uniform[select])]


def simulate(sc, scenario, seed):
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    sites = len(sc.classes)
    classes = sc.classes
    if scenario == 'flat':
        classes = np.full_like(classes, len(MULTIPLIERS) - 1)
    if scenario == 'common':
        classes = classes + len(MULTIPLIERS)
    # Keep every branch's original draw fixed across arms, irrespective of the
    # number of selected sites. The spatial and excess masks are disjoint.
    base, local, latent = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    aa = sc.aa
    order = np.argsort(aa, kind='stable')
    selector = local.random(sites)
    second = (selector >= COUPLING) & (selector < 2 * COUPLING)
    common = local.random(sites)
    by_aa = local.random((sites, aa.max() + 1))
    spatial = scenario.startswith('contact') or scenario == 'random'
    if spatial:
        choices = sc.neighbors['random' if scenario == 'random' else 'contact']
        driver = np.array([local.choice(opts) if len(opts) else -1 for opts in choices])
        active = (selector < COUPLING) & (driver >= 0)
    states, inherited, events = {}, {}, {}
    for i, parent, d in sc.nodes:
        if parent is None:
            states[i] = base.choice(len(sc.pi), size=sites, p=sc.pi)
            inherited[i] = latent.random(sites)
            continue
        source = states[parent]
        p = sc.transition[d][classes, source]
        dest = sim.sample_states(p, base.random(sites))
        states[i] = dest
        if i not in sc.tips:
            keep = latent.random(sites) < np.exp(-DECAY * d)
            inherited[i] = np.where(keep, inherited[parent], latent.random(sites))
            continue
        if sc.nodes[0][0] == parent:
            continue
        nonsyn = aa[source] != aa[dest]
        syn = (~nonsyn) & (source != dest)
        if spatial:
            u = by_aa[np.arange(sites), aa[source[driver]]]
            couple(p, source, dest, aa, order, active, u)
        if scenario == 'drift' or (scenario in ('signal', 'contact_signal', 'contact_uniform') and i in sc.focal):
            u = common if scenario == 'contact_uniform' else inherited[parent]
            couple(p, source, dest, aa, order, second, u)
        if not (np.array_equal(nonsyn, aa[source] != aa[dest]) and
                np.array_equal(syn, (source != dest) & ~nonsyn)):
            raise AssertionError('Coupling changed an N or S event indicator')
        if i in sc.focal:
            events[i] = np.stack([np.where(nonsyn, aa[dest], -1), np.where(syn, dest, -1)])
    counts = []
    for a, b in sc.pairs[sc.test]:
        counts.append(((events[a] >= 0) & (events[a] == events[b])).sum(axis=1))
    return {i: states[i] for i in sc.tips}, np.array(counts)
