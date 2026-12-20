"""Fixed-tree codon simulations, joint edge inference and any2spe profiles."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from csubst import endpoint, endpoint_io, empirical_urn as urn, genetic_code, parser_iqtree, parser_misc
from csubst.main_simulate import get_pyvolve_codon_order

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / p) for p in ('ancestral_arity', 'ancestral_robust')]
from projections import choose, distances, empirical_profiles, parent_distance  # noqa: E402

SITES = 192
TIPS = np.arange(15, 31)
BRANCHES = np.arange(3, 31)
FOCAL = {'near': TIPS[:8], 'far': TIPS.reshape(4, 4)[:, :2].ravel()}
SCENARIOS = ('one', 'three', 'hot')


def kernel():
    path = HERE.parents[1] / 'csubst/dataset/PGK.alignment.fa.iqtree'
    codons = get_pyvolve_codon_order()
    info = parser_iqtree.read_iqtree(dict(path_iqtree_iqtree=str(path), codon_orders=codons, float_type=np.float64))
    assert info['substitution_model'].split('+')[0] == 'ECMK07'
    pi = info['equilibrium_frequency'].copy()
    pi /= pi.sum()
    exch = parser_misc.read_exchangeability_matrix('substitution_matrix/ECMunrest.dat', codons)
    q = parser_misc.exchangeability2Q(exch, pi)
    code = {codon: aa for aa, codon in genetic_code.get_codon_table(1)}
    aa = np.unique([code[c] for c in codons], return_inverse=True)[1]
    return q, pi, aa


class Tree:
    def __init__(self):
        self.parents = (np.arange(31)-1)//2
        lengths = np.repeat([0., .20, .09, .04, .20], [1, 2, 4, 8, 16])
        self.lengths = lengths
        q, self.pi, self.aa = kernel()
        self.model = endpoint.EndpointModel(self.parents, lengths, q, self.pi, [.4, 1.6], [.5, .5])
        self.map = np.eye(20)[self.aa]
        self.groups = [np.flatnonzero(self.aa == j) for j in range(20)]
        self.cfg = dict(asrv='empirical_all', _asrv_training_ids=BRANCHES,
                        amino_acid_orders=range(20), synonymous_indices=self.groups, max_synonymous_size=6,
                        float_type=np.float64)
        args = self.cfg, ('N', 'S'), {'N': self.map}, ('any2spe',)
        self.observed = endpoint_io._projection_transform(*args)
        self.predicted = endpoint_io._projection_transform(*args, predictive=True)
        self.ps = np.stack([[self.model.transition(b, c) for c in range(2)] for b in range(1, 31)])
        self.cdf = self.ps.cumsum(axis=-1)
        self.cdf[..., -1] = 1.
        ancestors = [set() for _ in self.parents]
        for i in range(1, 31):
            p = self.parents[i]
            ancestors[i] = ancestors[p] | {p}
        a = self.parents
        self.pairs = np.array([(i, j) for i, j in combinations(BRANCHES, 2)
                               if a[i] != a[j] and i not in ancestors[j]])
        self.index = np.full((31, 31), -1, dtype=int)
        i, j = self.pairs.T
        self.index[i, j] = self.index[j, i] = np.arange(len(i))
        self.ids = {k: choose(self.index, k, 0, 0) for k in (2, 3)}
        self.focal = {(key, k): np.isin(ids, tips).all(axis=1)
                      for key, tips in FOCAL.items() for k, ids in self.ids.items()}
        assert all(self.focal[key, k].sum() == n for key in FOCAL for k, n in [(2, 24), (3, 32)])

    def simulate(self, seed):
        rng = np.random.default_rng(seed)
        classes = rng.integers(2, size=SITES)
        states = np.empty((31, SITES), dtype=int)
        states[0] = rng.choice(len(self.pi), size=SITES, p=self.pi)
        for b in range(1, 31):
            cdf = self.cdf[b-1, classes, states[self.parents[b]]]
            states[b] = (rng.random((SITES, 1)) > cdf).sum(axis=1)
        return states, classes

    def events(self, states):
        parents = states[self.parents]
        # -1 denotes the root's missing incoming edge, not a tip index.
        parents[0] = states[0]
        change = self.aa[states] != self.aa[parents]
        return change, (~change) & (states != parents)

    def alternatives(self, states, classes, key, seed):
        # Select sites by opportunities for a triple, before comparing destinations.
        rng = np.random.default_rng(seed)
        n, s = self.events(states)
        tips = FOCAL[key]
        eligible = n[tips].reshape(4, 2, SITES).any(axis=1).sum(axis=0) >= 3
        candidates = rng.permutation(np.flatnonzero(eligible))
        most = candidates[np.argsort(-n[tips].sum(axis=0)[candidates], kind='stable')[:1]]
        edited = states.copy()
        for site in np.unique(np.r_[most, candidates[:3]]):
            active = tips[n[tips, site]]
            source = states[self.parents[active], site]
            allowed = ~np.isin(self.aa, self.aa[source])
            p = self.pi*allowed
            target = self.aa[rng.choice(len(p), p=p/p.sum())]
            codons = self.groups[target]
            for b, parent in zip(active, source, strict=True):
                weights = self.ps[b-1, classes[site], parent, codons]
                edited[b, site] = rng.choice(codons, p=weights/weights.sum())
        for scenario, sites in zip(SCENARIOS, (candidates[:1], candidates[:3], most), strict=True):
            alt = states.copy()
            alt[:, sites] = edited[:, sites]
            nn, ss = self.events(alt)
            assert np.array_equal(nn, n) and np.array_equal(ss, s)
            yield scenario, alt, sites

    def truth(self, states, key, k):
        ids = self.ids[k][self.focal[key, k]]
        n, s = self.events(states)
        def count(change, value):
            same = (value[ids] == value[ids[:, :1]]).all(axis=1)
            return int((same & change[ids].all(axis=1)).sum())
        return count(n, self.aa[states]), count(s, states)

    def transform(self, left, right, transition):
        out = self.observed(left, right, transition)
        route = self.map.T @ ((left.T @ right)*transition) @ self.map
        np.fill_diagonal(route, 0.)
        out['route'] = route
        return out

    def infer(self, states):
        tips = {i: np.eye(61)[states[i]] for i in TIPS}
        shape = (31, SITES)
        nodes = np.zeros((*shape, 61))
        routes = np.zeros((31, 20, 20))
        syn = np.zeros((31, 20, 6))
        counts = np.zeros(shape)
        values = {m: {'N': np.zeros((31, 20, SITES)), 'S': np.zeros((31, 120, SITES))}
                  for m in ('observed', 'codon')}
        for r in self.model.iter_blocks(tips, block_size=SITES, branch_ids=BRANCHES,
                                        transform=self.transform, predictive=True,
                                        predictive_transform=self.predicted):
            b = r.child
            nodes[b] = r.node
            if b < 3:
                continue
            routes[b] = r.reduced['route']
            syn[b] = r.reduced['S', 'any2spe'].sum(axis=0)
            for ch in 'NS':
                counts[b] += r.reduced[ch, 'any2any'].sum(axis=1)
                for m, vec in [('observed', r.reduced), ('codon', r.reduced_predictive)]:
                    values[m][ch][b] = vec[ch, 'any2spe'].reshape(SITES, -1).T
        parent = nodes[self.parents] @ self.map
        eligible = np.broadcast_to((np.arange(31) >= 3)[:, None], shape)
        data = urn._BranchData(self.parents, eligible[:, 0], self.groups, eligible, parent,
                               np.arange(31), counts.mean(axis=1), counts, routes, syn)
        rates = urn._fit(data, BRANCHES)
        rates.s_draw_totals = urn._pool_s_destinations(nodes, data, BRANCHES, rates.s_rate)
        cfg = dict(self.cfg, state_cdn=nodes)
        values['empirical_all'] = {ch: empirical_profiles(cfg, data, rates, ch)['any2spe'] for ch in 'NS'}
        tv, valid = parent_distance(parent, self.pairs)
        assert valid.all()
        graph = self.index, tv, valid, np.zeros(len(tv))
        features = {k: distances(ids, graph)[0] for k, ids in self.ids.items()}
        return values, features
