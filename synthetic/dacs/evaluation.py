"""Damage set Dmg(W0): simulator (Sec. 3.2, the definition), Lemma 2
static form, and Evaluator (all-pairs distances, for the heuristics).
v0 is always damaged; unreachable vertices never are."""

import math
from collections import deque

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

INF = float("inf")


def _clean(W0, v0):
    return {u for u in W0 if u != v0}


def simulate_damage(G, v0, W0):
    """Damage set by the Sec. 3.2 update rules (definition)."""
    W = _clean(W0, v0)
    M = {v0}
    dmg = {v0}
    for _ in range(G.number_of_nodes() + 2):
        if not M:
            break
        # Step 1: malware spreads first; it cannot enter a vertex held
        # by a beneficial agent at the current time.
        m_star = set(M)
        for v in M:
            m_star.update(G[v])
        m_star -= W
        dmg |= m_star
        # Step 2: beneficial agents spread and disinfect; on simultaneous
        # arrival the beneficial agent wins (the vertex is damaged but
        # does not propagate the malware further).
        new_w = set(W)
        for v in W:
            new_w.update(G[v])
        new_m = m_star - new_w
        if new_m == M and new_w == W:
            break
        M, W = new_m, new_w
    return dmg


def _bfs_dist(G, sources):
    dist = {}
    dq = deque()
    for s in sources:
        if s not in dist:
            dist[s] = 0
            dq.append(s)
    while dq:
        x = dq.popleft()
        for y in G[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                dq.append(y)
    return dist


def damage_static(G, v0, W0):
    """Damage set by Lemma 2: (C1) reachable, (C2) T_M(v) <= T_W(v), and
    (C3) some predecessor u of v (T_M(u) = T_M(v) - 1) has T_W(u) >= T_M(v).

    ``T_M`` and ``T_W`` are plain (unblocked) graph distances.
    """
    W0 = _clean(W0, v0)
    tm = _bfs_dist(G, [v0])
    tw = _bfs_dist(G, list(W0)) if W0 else {}
    dmg = {v0}
    for v, t in tm.items():
        if v == v0 or t > tw.get(v, INF):
            continue
        if any(tm.get(u, INF) == t - 1 and tw.get(u, INF) >= t for u in G[v]):
            dmg.add(v)
    return dmg


def cost_of(G, v0, W0, w):
    """``(cost, damage_count)`` of placement ``W0``, via the simulator."""
    W0 = _clean(W0, v0)
    dmg = simulate_damage(G, v0, W0)
    return w * len(W0) + len(dmg), len(dmg)


class Evaluator:
    """All-pairs distances once, then Lemma 2 per placement. Vertices 0..n-1."""

    def __init__(self, G, v0):
        n = G.number_of_nodes()
        if set(G.nodes) != set(range(n)):
            raise ValueError("Evaluator requires vertices labeled 0..n-1")
        self.G, self.v0, self.n = G, v0, n
        A = nx.to_scipy_sparse_array(
            G, nodelist=list(range(n)), format="csr", dtype=float)
        A.indices = A.indices.astype(np.int32)
        A.indptr = A.indptr.astype(np.int32)
        self.D = shortest_path(A, unweighted=True)   # D[u, v]
        self.TM = self.D[v0].copy()
        self.reachable = np.isfinite(self.TM)
        rows, cols = A.nonzero()
        keep = self.reachable[rows] & (self.TM[cols] == self.TM[rows] - 1)
        self.P = csr_matrix(
            (np.ones(int(keep.sum())), (rows[keep], cols[keep])),
            shape=(n, n))
        self._rows_p = np.repeat(np.arange(n), np.diff(self.P.indptr))
        self._cols_p = self.P.indices

    def tw_of(self, W0):
        W0 = [u for u in set(W0) if u != self.v0]
        if not W0:
            return np.full(self.n, INF)
        return self.D[W0].min(axis=0)

    def damage_from_tw(self, TW):
        """Boolean damage mask from an arrival-time vector ``TW``."""
        # (C3): exists predecessor u of v with TW[u] >= TM[v]
        ok = TW[self._cols_p] >= self.TM[self._rows_p]
        c3 = np.zeros(self.n, dtype=bool)
        if ok.any():
            c3[np.unique(self._rows_p[ok])] = True
        dmg = self.reachable & (self.TM <= TW) & c3
        dmg[self.v0] = True
        return dmg

    def damage(self, W0):
        return set(np.flatnonzero(self.damage_from_tw(self.tw_of(W0))).tolist())

    def cost(self, W0, w):
        """``(cost, damage_count)`` of placement ``W0``."""
        W0 = _clean(W0, self.v0)
        dmg = int(self.damage_from_tw(self.tw_of(W0)).sum())
        return w * len(W0) + dmg, dmg
