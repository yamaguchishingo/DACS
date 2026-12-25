"""Exact solvers. Vertices must be 0..n-1. Return dict has placement,
k, cost (including v0's damage), optimal, time; on timeout the best
incumbent, or None.

solve_dacs_static: Sec. 5 MIP; coefficients in {-1, 0, 1}, constraints
for v only from the ball of radius T_M(v) (Sec. 6.1).
solve_dacs_time_expanded: Sec. 6.3 comparison form.
solve_mvcrs: minimum s-t cut (Sec. 6.6 form); solve_mvcrs_mip: the
Sec. 6.4 MIP. Same optimum."""

import itertools
import time

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from .evaluation import simulate_damage


def _check(G, v0, w):
    n = G.number_of_nodes()
    if set(G.nodes) != set(range(n)):
        raise ValueError("solvers require vertices labeled 0..n-1")
    if v0 not in G:
        raise ValueError("v0 is not a vertex of G")
    if w < 0:
        raise ValueError("w must be nonnegative")
    return n


def _distances(G):
    n = G.number_of_nodes()
    A = nx.to_scipy_sparse_array(
        G, nodelist=list(range(n)), format="csr", dtype=float)
    A.indices = A.indices.astype(np.int32)
    A.indptr = A.indptr.astype(np.int32)
    return shortest_path(A, unweighted=True)


def _milp_result(res, placement, objective_offset, t0, extra):
    out = dict(
        optimal=bool(res.status == 0),
        status=int(res.status),
        mip_gap=(float(res.mip_gap)
                 if getattr(res, "mip_gap", None) is not None else None),
        dual_bound=(float(res.mip_dual_bound) + objective_offset
                    if getattr(res, "mip_dual_bound", None) is not None
                    else None),
        time=time.time() - t0,
        **extra,
    )
    if res.x is None:
        out.update(placement=None, k=None, cost=None)
    else:
        out.update(placement=sorted(placement), k=len(placement),
                   cost=float(res.fun) + objective_offset)
    return out


def solve_dacs_static(G, v0, w, time_limit=600.0):
    """DACS optimum by the static MIP of manuscript Sec. 5.

    Variables (5 blocks of size n): ``x = x_W(., 0)`` (placement),
    ``a = x_W(v, T_M(v)-1)``, ``b = x_W(v, T_M(v))``,
    ``m = x_M(v, T_M(v))``, ``p = x_{M+}(v, T_M(v))``.  For ``T_M(v) = 1``,
    ``a`` is the same variable as ``x``.  Constraints are (L1a), (L1b),
    (L2), (L3), (L4) of Sec. 5.1.  The objective omits the constant damage
    of ``v0``; it is added back in the returned ``cost``.
    """
    n = _check(G, v0, w)
    t0 = time.time()
    D = _distances(G)
    TM = D[v0]
    reach = np.isfinite(TM)
    T = np.where(reach, TM, -1).astype(int)
    others = np.flatnonzero(reach & (np.arange(n) != v0))
    x, a, b, m, p = (np.arange(n) + k * n for k in range(5))
    a = np.where(T == 1, x, a)          # T_M = 1: a and x are one variable
    rows, cols, vals, nrow = [], [], [], 0

    def add(col_blocks, coefficients):
        nonlocal nrow
        k = len(col_blocks[0])
        for c, val in zip(col_blocks, coefficients):
            rows.append(np.arange(nrow, nrow + k))
            cols.append(c)
            vals.append(np.full(k, float(val)))
        nrow += k

    # (L1a), (L1b): y(v) - sum_{d(u, v) <= t} x(u) <= 0
    for y, off, vs in ((a, 1, others[T[others] > 1]), (b, 0, others)):
        if len(vs) == 0:
            continue
        within = D[vs] <= (T[vs] - off)[:, None]
        within[:, v0] = False
        i, u = np.nonzero(within)
        rows += [np.arange(nrow, nrow + len(vs)), nrow + i]
        cols += [y[vs], x[u]]
        vals += [np.ones(len(vs)), -np.ones(len(u))]
        nrow += len(vs)
    # (L2), (L3): m(u) - b(v) - m(v) <= 0, m(u) - a(v) - p(v) <= 0
    # for every predecessor edge u -> v (T_M(u) = T_M(v) - 1).
    edges = np.array([(u, v) for u, v in G.edges()]
                     + [(v, u) for u, v in G.edges()], dtype=int).reshape(-1, 2)
    if len(edges):
        u, v = edges[:, 0], edges[:, 1]
        keep = (v != v0) & reach[u] & reach[v] & (T[u] == T[v] - 1)
        u, v = u[keep], v[keep]
        if len(u):
            add((m[u], b[v], m[v]), (1, -1, -1))
            add((m[u], a[v], p[v]), (1, -1, -1))
    lb, ub = np.zeros(5 * n), np.ones(5 * n)
    ub[x[v0]] = 0
    lb[m[v0]] = 1                       # (L4)
    ub[x[~reach]] = 0                   # placing beyond reach is useless
    c = np.zeros(5 * n)
    c[x] = w
    c[p[others]] = 1.0
    extra = dict(formulation="static", nvars=5 * n, ncons=nrow)
    if nrow == 0:                       # v0 isolated
        return dict(placement=[], k=0, cost=1.0, optimal=True, status=0,
                    mip_gap=0.0, dual_bound=1.0, time=time.time() - t0,
                    **extra)
    A = coo_matrix((np.concatenate(vals),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(nrow, 5 * n)).tocsr()
    res = milp(c, integrality=np.ones(5 * n), bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A, -np.inf, 0),
               options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    placement = ([] if res.x is None
                 else [int(i) for i in np.flatnonzero(res.x[x] > 0.5)])
    return _milp_result(res, placement, 1.0, t0, extra)


def solve_dacs_time_expanded(G, v0, w, time_limit=60.0):
    """DACS optimum by the time-expanded MIP compared in Sec. 6.3.

    Variables ``y_v`` (placement) and ``x_W(v, t)``, ``x_M(v, t)``,
    ``x_{M+}(v, t)`` for ``t = 0..T`` with ``T = max_v T_M(v)`` over the
    vertices reachable from ``v0``, plus damage variables ``z_v``.
    One-sided inequalities, as used in the Sec. 6.3 comparison.
    """
    n = _check(G, v0, w)
    t0 = time.time()
    D = _distances(G)
    TM = D[v0]
    T = int(TM[np.isfinite(TM)].max()) if np.isfinite(TM).any() else 0
    idx = {}

    def var(key):
        idx[key] = len(idx)
        return idx[key]

    for v in range(n):
        if v != v0:
            var(("y", v))
    for t in range(T + 1):
        for v in range(n):
            var(("W", v, t))
            var(("M", v, t))
            var(("P", v, t))
    for v in range(n):
        var(("z", v))
    nv = len(idx)
    lb, ub = np.zeros(nv), np.ones(nv)
    rows, cols, vals, rhs = [], [], [], []

    def add_le(terms, bound=0.0):
        r = len(rhs)
        for key, cf in terms:
            rows.append(r)
            cols.append(idx[key])
            vals.append(cf)
        rhs.append(bound)

    closed = {v: [v] + list(G[v]) for v in range(n)}
    for v in range(n):
        if v == v0:
            ub[idx[("W", v, 0)]] = 0
            lb[idx[("M", v, 0)]] = 1
            lb[idx[("P", v, 0)]] = 1
        else:
            add_le([(("W", v, 0), 1), (("y", v), -1)])
            add_le([(("y", v), 1), (("W", v, 0), -1)])
            ub[idx[("M", v, 0)]] = 0
            ub[idx[("P", v, 0)]] = 0
    for t in range(T):
        for v in range(n):
            nb = closed[v]
            # x_W(v, t+1) <= sum_{u in N[v]} x_W(u, t)
            add_le([(("W", v, t + 1), 1)]
                   + [(("W", u, t), -1) for u in nb])
            # x_{M+}(v, t+1) >= x_M(u, t) - x_W(v, t) for u in N[v]
            for u in nb:
                add_le([(("M", u, t), 1), (("W", v, t), -1),
                        (("P", v, t + 1), -1)])
            # x_M(v, t+1) >= x_{M+}(v, t+1) - x_W(v, t+1)
            add_le([(("P", v, t + 1), 1), (("W", v, t + 1), -1),
                    (("M", v, t + 1), -1)])
    for v in range(n):
        for t in range(T + 1):
            add_le([(("P", v, t), 1), (("z", v), -1)])
    c = np.zeros(nv)
    for v in range(n):
        if v != v0:
            c[idx[("y", v)]] = w
        c[idx[("z", v)]] = 1.0
    A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), nv)).tocsr()
    res = milp(c, integrality=np.ones(nv), bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A, -np.inf, np.array(rhs, float)),
               options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    placement = ([] if res.x is None else
                 [v for v in range(n)
                  if v != v0 and res.x[idx[("y", v)]] > 0.5])
    return _milp_result(res, placement, 0.0, t0,
                        dict(formulation="time-expanded", nvars=nv,
                             ncons=len(rhs), T=T))


def mvcrs_cost(G, v0, C, w):
    """``(cost, reached)`` of a non-spreading placement ``C``:
    ``w * |C| + |Reach(G - C, v0)|``."""
    C = {u for u in C if u != v0}
    reached = {v0}
    stack = [v0]
    while stack:
        u = stack.pop()
        for v in G[u]:
            if v not in reached and v not in C:
                reached.add(v)
                stack.append(v)
    return w * len(C) + len(reached), reached


def solve_mvcrs(G, v0, w):
    """MVCRS optimum as a minimum s-t cut (Sec. 6.6 form).

    Vertex splitting: cutting ``(v, in) -> (v, out)`` (capacity ``w``)
    means placing a defender at ``v``; cutting ``(v, out) -> t``
    (capacity 1) means ``v`` is reached.  The returned cost includes the
    unavoidable reached vertex ``v0``.
    """
    n = _check(G, v0, w)
    t0 = time.time()
    H = nx.DiGraph()
    sink = "t"
    H.add_node(sink)
    H.add_node((v0, "out"))
    for v in range(n):
        if v != v0:
            H.add_edge((v, "in"), (v, "out"), capacity=w)
            H.add_edge((v, "out"), sink, capacity=1)
        for u in G[v]:
            if u != v0:
                H.add_edge((v, "out"), (u, "in"))   # infinite capacity
    value, (side, _) = nx.minimum_cut(H, (v0, "out"), sink)
    placement = [v for v in range(n)
                 if v != v0 and (v, "in") in side and (v, "out") not in side]
    cost, reached = mvcrs_cost(G, v0, placement, w)
    return dict(placement=placement, k=len(placement), cost=cost,
                cut_value=float(value) + 1.0, reached=sorted(reached),
                optimal=True, time=time.time() - t0,
                formulation="mvcrs-mincut")


def solve_mvcrs_mip(G, v0, w, time_limit=600.0):
    """MVCRS optimum by the MIP formulation used in Sec. 6.4.

    Variables ``y_v`` (placement) and ``r_v`` (reached), with
    ``r_v >= r_u - y_v`` for every directed edge ``u -> v``.
    """
    n = _check(G, v0, w)
    t0 = time.time()
    comp = sorted(nx.node_connected_component(G, v0))
    idx = {}
    for u in comp:
        idx[("y", u)] = len(idx)
    for u in comp:
        idx[("r", u)] = len(idx)
    nv = len(idx)
    lb, ub = np.zeros(nv), np.ones(nv)
    lb[idx[("r", v0)]] = 1
    ub[idx[("y", v0)]] = 0
    rows, cols, vals = [], [], []
    in_comp = set(comp)
    for a, b in G.edges():
        if a not in in_comp or b not in in_comp:
            continue
        for u, v in ((a, b), (b, a)):
            r = len(rows) // 3
            rows += [r, r, r]
            cols += [idx[("r", u)], idx[("r", v)], idx[("y", v)]]
            vals += [1, -1, -1]
    ncons = len(rows) // 3
    c = np.zeros(nv)
    for u in comp:
        c[idx[("y", u)]] = w
        c[idx[("r", u)]] = 1.0
    constraints = []
    if ncons:
        A = coo_matrix((vals, (rows, cols)), shape=(ncons, nv)).tocsr()
        constraints = [LinearConstraint(A, -np.inf, 0)]
    res = milp(c, integrality=np.ones(nv), bounds=Bounds(lb, ub),
               constraints=constraints,
               options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    placement = ([] if res.x is None else
                 [u for u in comp if res.x[idx[("y", u)]] > 0.5])
    out = _milp_result(res, placement, 0.0, t0,
                       dict(formulation="mvcrs-mip", nvars=nv, ncons=ncons))
    if out["placement"] is not None:
        _, reached = mvcrs_cost(G, v0, out["placement"], w)
        out["reached"] = sorted(reached)
    return out


def brute_force_dacs(G, v0, w):
    """DACS optimum by enumerating all placements (small graphs only).

    Returns ``(cost, placement)``; cost is evaluated by the simulator.
    """
    _check(G, v0, w)
    cand = [u for u in range(G.number_of_nodes()) if u != v0]
    best_cost, best = None, []
    for k in range(len(cand) + 1):
        for W0 in itertools.combinations(cand, k):
            cost = w * k + len(simulate_damage(G, v0, W0))
            if best_cost is None or cost < best_cost - 1e-9:
                best_cost, best = cost, list(W0)
    return best_cost, best


def brute_force_mvcrs(G, v0, w):
    """MVCRS optimum by enumerating all placements (small graphs only)."""
    _check(G, v0, w)
    cand = [u for u in range(G.number_of_nodes()) if u != v0]
    best_cost, best = None, []
    for k in range(len(cand) + 1):
        for C in itertools.combinations(cand, k):
            cost, _ = mvcrs_cost(G, v0, C, w)
            if best_cost is None or cost < best_cost - 1e-9:
                best_cost, best = cost, list(C)
    return best_cost, best
