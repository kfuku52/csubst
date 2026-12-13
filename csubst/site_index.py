"""Stream independent, site-supported branch combinations across fixed draws.

The index is a conservative proposal mechanism. get_cb applies the actual
site threshold and sums over the complete alignment before any hit is kept.
"""
from functools import lru_cache
from heapq import merge
from itertools import groupby
from operator import itemgetter

import numpy as np

from csubst import combination


# Branch probability projections sum over ancestral states. Allow for roundoff
# slightly above one, including float32 inputs. Validate this bound on ingestion.
_MAX_EVENT = 1.00001
_MAX_GRAPH_ROWS = 1024
_GRAPH_BYTES = 128 << 20


def build_index(projection, num_site, branches, minimum, max_arity):
    """Read only targeted rows. Keep the full destination vector at each retained site."""
    width = projection.shape[1] // num_site
    # Even if every remaining factor were _MAX_EVENT, a smaller prefix
    # could never reach the cutoff. Keep threshold ties for exact scoring.
    lower = minimum * (1 - 1.e-9) * _MAX_EVENT ** -min(max_arity, len(branches))
    if lower <= np.finfo(float).tiny:
        raise ValueError('Site PP threshold is too small for the requested arity.')
    sites = {}
    chunk = max(1, (16 << 20) // (8 * projection.shape[1]))
    ids = np.array(sorted(branches), dtype=np.int64)
    for start in range(0, len(ids), chunk):
        batch = ids[start:start + chunk]
        rows = projection[batch].toarray().reshape(len(batch), width, num_site)
        if not (rows.min() >= 0 and rows.max() <= _MAX_EVENT):
            raise ValueError('Site index requires finite branch event probabilities in [0, 1].')
        for row, bid in zip(rows, batch.tolist()):
            for site in np.flatnonzero(row.sum(axis=0, dtype=np.float64) >= lower):
                here, values = sites.setdefault(int(site), ([], []))
                here.append(bid)
                values.append(row[:, site].copy())
    result = []
    for site in list(sites):
        ids, vectors = sites.pop(site)
        if len(ids) >= 2:
            result.append((np.asarray(ids, dtype=np.int64), np.asarray(vectors, dtype=np.float64)))
    return result, lower


class DrawBlock:
    """Each bit identifies a draw. Dependency groups are local to their draw."""

    def __init__(self, index, draws, dependencies, max_arity):
        masks = {}
        groups = {}
        for number, (pool, excluded) in enumerate(draws):
            bit = 1 << number
            for bid in pool:
                masks[bid] = masks.get(bid, 0) | bit
            for label, group in enumerate(excluded):
                for bid in group:
                    group_bits = groups.setdefault(bid, {})
                    group_bits[label] = group_bits.get(label, 0) | bit

        @lru_cache(maxsize=65536)
        def compatible(left, right):
            if not dependencies[left].isdisjoint(dependencies[right]):
                return 0
            shared = masks[left] & masks[right]
            for label, bits in groups.get(left, {}).items():
                shared &= ~(bits & groups.get(right, {}).get(label, 0))
            return shared

        self.compatible = compatible
        self.masks = masks
        self.graphs = {}
        self.available = _GRAPH_BYTES
        self.plans = []
        self.lower = index[1]
        for ids, values in index[0]:
            selected = [i for i, bid in enumerate(ids.tolist()) if bid in masks]
            cap = min(len(selected), max_arity)
            if cap < 2:
                continue
            v = values[selected]
            # Maximize each destination independently, ignoring all exclusions.
            best = np.sort(v, axis=0)[::-1][:cap]
            possible = np.flatnonzero(np.cumprod(best, axis=0).sum(axis=1) >= self.lower)
            if len(possible) and possible[-1] >= 1:
                self.plans.append((ids[selected], v, int(possible[-1]) + 1))

    def _graph(self, site, ids):
        if site in self.graphs:
            return self.graphs[site]
        ids = ids.tolist()
        masks = np.array([self.masks[i] for i in ids], dtype=np.uint64)
        # Lexicographic walks only visit i < j. Each row starts at column
        # i + 1, so the upper triangle needs no diagonal or row pointers.
        n = len(ids)
        edges = np.zeros(n * (n - 1) // 2, dtype=np.uint64)
        ii, jj = np.nonzero(np.triu((masks[:, None] & masks) != 0, 1))
        offsets = ii * (2 * n - ii - 1) // 2 + jj - ii - 1
        edges[offsets] = np.fromiter(
            (self.compatible(ids[i], ids[j]) for i, j in zip(ii.tolist(), jj.tolist())),
            dtype=np.uint64, count=len(ii),
        )
        cost = edges.nbytes + masks.nbytes
        if cost <= self.available:
            self.graphs[site] = edges, masks
            self.available -= cost
        return edges, masks

    def _python(self, ids, values, arity, pending, after):
        ids = ids.tolist()

        def visit(prefix, choices, product):
            need = arity - len(prefix)
            for i in range(len(choices) - need + 1):
                row, mask = choices[i]
                key = prefix + (ids[row],)
                if key < after[:len(key)]:
                    continue
                pp = values[row] if product is None else product * values[row]
                if pp.sum() < self.lower:
                    continue
                if need == 1:
                    if key != after:
                        yield key, mask
                    continue
                tail = []
                for other, active in choices[i + 1:]:
                    shared = mask & active & self.compatible(ids[row], ids[other])
                    if shared:
                        tail.append((other, shared))
                if len(tail) >= need - 1:
                    yield from visit(key, tail, pp)

        allowed = [(i, self.masks[bid] & pending) for i, bid in enumerate(ids) if self.masks[bid] & pending]
        yield from visit((), allowed, None)

    def _site(self, site, ids, values, arity, pending, after):
        native = getattr(combination.combination_cy, 'site_candidate_page', None)
        if native is None or len(ids) > _MAX_GRAPH_ROWS or arity > 64:
            yield from self._python(ids, values, arity, pending, after)
            return
        # A heap merge suspends one iterator per site. Grow the page only
        # when a site actually has multiple pages.
        size = 16
        while True:
            graph = self._graph(site, ids)
            try:
                keys, hits = native(ids, values, *graph,
                                    np.asarray(after, dtype=np.int64), pending, self.lower, arity, size)
            except Exception as exc:
                combination._warn_cython_fallback('site_candidate_page', exc)
                yield from self._python(ids, values, arity, pending, after)
                return
            del graph
            for key, mask in zip(keys, hits):
                yield tuple(key.tolist()), int(mask)
            if len(keys) < size:
                return
            after = tuple(keys[-1].tolist())
            size = 512

    def candidates(self, arity, pending, after=()):
        streams = (self._site(i, ids, values, arity, pending, after)
                   for i, (ids, values, cap) in enumerate(self.plans) if cap >= arity)
        ordered = merge(*streams, key=itemgetter(0))
        for branches, events in groupby(ordered, key=itemgetter(0)):
            mask = 0
            for _, here in events:
                mask |= here
            yield branches, mask
