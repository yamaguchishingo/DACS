"""H0-H5 (Sec. 6.5). Conditions, same in both evaluations:
H2 ties by T_M(u) then label; H3 betweenness with at most 200 sampled
sources, seed 0 (exact for n <= 200); H5 annealing 3000 iterations,
add/delete/swap 0.4/0.3/0.3, temperature max(1, w) -> 0, driven by
random.Random(0) for every instance, from the best of H0/H1/H2/H4.
h2_tie="label" and annealing_rng="numpy" are leftovers, not used.

Times are total times: distance precomputation plus method time;
for H5 also the initial solution. Breakdown in precomp_time /
method_time (H5: method_time is annealing only, init_name/init_time
for the initial solution). time is an alias of total_time."""

import math
import random
import time

import networkx as nx
import numpy as np

from .evaluation import INF, Evaluator


def _candidates(ev):
    return [u for u in range(ev.n) if u != ev.v0 and ev.reachable[u]]


def prefix_best(ev, order, w, kmax):
    """Best prefix of ``order`` (length ``k = 0..kmax``) by true cost.

    Ties keep the smallest ``k``.  Returns ``(placement, cost, damage)``.
    """
    best_W, (best_c, best_dmg) = [], ev.cost([], w)
    TW = np.full(ev.n, INF)
    W = []
    for u in order[:kmax]:
        W = W + [u]
        TW = np.minimum(TW, ev.D[u])
        dmg = int(ev.damage_from_tw(TW).sum())
        c = w * len(W) + dmg
        if c < best_c - 1e-12:
            best_c, best_W, best_dmg = c, list(W), dmg
    return best_W, best_c, best_dmg


def greedy(ev, w):
    """H4: sequentially add the vertex with the largest cost decrease.

    Candidate costs are evaluated in vectorized chunks; ties keep the
    smallest label, as in the original notebook's sequential scan.
    """
    cand_all = _candidates(ev)
    W = []
    TW = np.full(ev.n, INF)
    cur_c, cur_dmg = ev.cost([], w)
    rows_p, cols_p = ev._rows_p, ev._cols_p
    while True:
        best_u, best_c, best_dmg = None, cur_c, cur_dmg
        cand = [u for u in cand_all if u not in W]
        chunk = 256
        for s in range(0, len(cand), chunk):
            cs = cand[s:s + chunk]
            TWc = np.minimum(TW[:, None], ev.D[cs].T)       # n x |cs|
            c2 = ev.reachable[:, None] & (ev.TM[:, None] <= TWc)
            ok_edges = TWc[cols_p] >= ev.TM[rows_p][:, None]
            c3 = np.zeros((ev.n, len(cs)), dtype=bool)
            np.maximum.at(c3, rows_p, ok_edges)
            dmg_mat = c2 & c3
            dmg_mat[ev.v0, :] = True
            dmgs = dmg_mat.sum(axis=0)
            costs = w * (len(W) + 1) + dmgs
            j = int(np.argmin(costs))
            if costs[j] < best_c - 1e-12:
                best_c, best_u, best_dmg = float(costs[j]), cs[j], int(dmgs[j])
        if best_u is None:
            break
        W.append(best_u)
        TW = np.minimum(TW, ev.D[best_u])
        cur_c, cur_dmg = best_c, best_dmg
    return W, cur_c, cur_dmg


def annealing_python(ev, w, init_W, seed=0, iters=3000):
    """H5 as in the original Sec. 6.5 notebook (``random.Random``)."""
    rng = random.Random(seed)
    cand = _candidates(ev)
    cur = set(init_W)
    cur_c, _ = ev.cost(cur, w)
    best, best_c, best_dmg = set(cur), cur_c, ev.cost(cur, w)[1]
    T0 = max(1.0, w)
    for it in range(iters):
        T = T0 * (1 - it / iters) + 1e-3
        new = set(cur)
        r = rng.random()
        if r < 0.4 or not new:          # add
            new.add(rng.choice(cand))
        elif r < 0.7:                   # delete
            new.discard(rng.choice(sorted(new)))
        else:                           # swap
            new.discard(rng.choice(sorted(new)))
            new.add(rng.choice(cand))
        c, dmg = ev.cost(new, w)
        if c <= cur_c or rng.random() < math.exp(-(c - cur_c) / T):
            cur, cur_c = new, c
            if c < best_c - 1e-12:
                best, best_c, best_dmg = set(new), c, dmg
    return sorted(best), best_c, best_dmg


def annealing_numpy(ev, w, init_W, seed, iters=3000):
    """H5 as in the larger-scale revision evaluation (NumPy RNG)."""
    rng = np.random.default_rng(seed)
    cand = _candidates(ev)
    W = list(init_W)
    cur_c, cur_dmg = ev.cost(W, w)
    best_W, best_c, best_dmg = list(W), cur_c, cur_dmg
    T0 = max(1.0, w)
    for it in range(iters):
        T = T0 * (1 - it / iters)
        r = rng.random()
        W2 = list(W)
        if r < 0.4 or not W2:           # add
            u = cand[rng.integers(len(cand))]
            if u in W2:
                continue
            W2.append(u)
        elif r < 0.7:                   # delete
            W2.pop(rng.integers(len(W2)))
        else:                           # swap
            W2.pop(rng.integers(len(W2)))
            u = cand[rng.integers(len(cand))]
            if u in W2:
                continue
            W2.append(u)
        c2, dmg2 = ev.cost(W2, w)
        delta = c2 - cur_c
        if delta <= 0 or (T > 0 and rng.random() < math.exp(-delta / T)):
            W, cur_c, cur_dmg = W2, c2, dmg2
            if c2 < best_c - 1e-12:
                best_W, best_c, best_dmg = list(W2), c2, dmg2
    return best_W, best_c, best_dmg


def run_heuristics(G, v0, w, h2_tie="distance", betweenness_k=None,
                   annealing_rng="python", annealing_seed=0,
                   annealing_iters=3000):
    """H0-H5 on one instance; per-method dicts, times as in module docstring."""
    if h2_tie not in ("distance", "label"):
        raise ValueError('h2_tie must be "distance" or "label"')
    if annealing_rng not in ("python", "numpy"):
        raise ValueError('annealing_rng must be "python" or "numpy"')
    t0 = time.perf_counter()
    ev = Evaluator(G, v0)
    precomp_time = time.perf_counter() - t0
    cand = _candidates(ev)
    kmax = 3 * G.degree(v0) + 5
    out = {}

    def record(name, fn):
        t0 = time.perf_counter()
        W, c, dmg = fn()
        method_time = time.perf_counter() - t0
        total_time = precomp_time + method_time
        out[name] = dict(placement=sorted(W), k=len(W), damage=int(dmg),
                         cost=float(c), method_time=method_time,
                         precomp_time=precomp_time,
                         total_time=total_time, time=total_time)
        return list(W)   # unsorted: H5 deletes/swaps by list position

    raw = {}
    raw["H0"] = record("H0", lambda: ([], *ev.cost([], w)))
    raw["H1"] = record("H1", lambda: (list(G[v0]), *ev.cost(list(G[v0]), w)))

    def h2():
        if h2_tie == "distance":
            deg_order = sorted(cand, key=lambda u: (-G.degree(u), ev.TM[u]))
        else:
            deg_order = sorted(cand, key=lambda u: (-G.degree(u), u))
        return prefix_best(ev, deg_order, w, kmax)
    raw["H2"] = record("H2", h2)

    def h3():
        if betweenness_k is None or betweenness_k >= ev.n:
            bc = nx.betweenness_centrality(G)
        else:
            bc = nx.betweenness_centrality(G, k=betweenness_k, seed=0)
        order = sorted(cand, key=lambda u: (-bc[u], u))
        return prefix_best(ev, order, w, kmax)
    record("H3", h3)
    raw["H4"] = record("H4", lambda: greedy(ev, w))

    init_name = min(("H0", "H1", "H2", "H4"), key=lambda m: out[m]["cost"])
    init_time = sum(out[m]["method_time"] for m in ("H0", "H1", "H2", "H4"))
    if annealing_rng == "python":
        record("H5", lambda: annealing_python(
            ev, w, raw[init_name], seed=annealing_seed,
            iters=annealing_iters))
    else:
        record("H5", lambda: annealing_numpy(
            ev, w, raw[init_name], seed=annealing_seed,
            iters=annealing_iters))
    # H5 total: distance precomputation + initial solution + annealing.
    out["H5"]["init_name"] = init_name
    out["H5"]["init_time"] = init_time
    out["H5"]["total_time"] = (precomp_time + init_time
                               + out["H5"]["method_time"])
    out["H5"]["time"] = out["H5"]["total_time"]
    return out
