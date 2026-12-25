"""MIP encoding of the original runs, kept separate from
../dacs/solvers.py on purpose: solvers.py uses 5n variables (T_M(v)=1
identified with placement) and mip_rel_gap=0, while the reported runs
used the encoding below and passed only the time limit (mip_rel_gap
at its default 1e-4, Sec. 6.1). Times/node counts/model sizes in
Secs. 6.3/6.5 belong to this encoding, so the runners use it.
Builders return (c, A, ub, lb, up, idx, stats) for
min c.x s.t. A x <= ub, lb <= x <= up."""

import time

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path


def dist_matrix(G):
    n = G.number_of_nodes()
    A = nx.to_scipy_sparse_array(G, nodelist=list(range(n)), format="csr",
                                 dtype=float)
    A.indices = A.indices.astype(np.int32)
    A.indptr = A.indptr.astype(np.int32)
    return shortest_path(A, unweighted=True)


def build_static(G, v0, w):
    """Static MIP of Sec. 5 (original encoding)."""
    n = G.number_of_nodes()
    D = dist_matrix(G)
    TM = D[v0]
    idx = {}

    def var(k):
        idx[k] = len(idx)
        return idx[k]

    for u in range(n):
        if u != v0:
            var(("y", u))
    for v in range(n):
        if v != v0:
            var(("b", v))
            var(("c", v))
    for v in range(n):
        var(("s", v))
        var(("z", v))
    nv = len(idx)
    lb, up = np.zeros(nv), np.ones(nv)
    lb[idx[("s", v0)]] = 1
    lb[idx[("z", v0)]] = 1
    rows, cols, vals, ub = [], [], [], []

    def add_le(terms, rhs=0.0):
        r = len(ub)
        for k, cf in terms:
            rows.append(r)
            cols.append(idx[k])
            vals.append(cf)
        ub.append(rhs)

    ball_lt_sizes, ball_le_sizes = [], []
    for v in range(n):
        if v == v0:
            continue
        tm = TM[v]
        if tm == 1:
            # x_W(v, 0) is the placement variable itself (Sec. 5.1).
            add_le([(("b", v), 1), (("y", v), -1)])
            add_le([(("y", v), 1), (("b", v), -1)])
            ball_lt_sizes.append(1)
        else:
            ult = [u for u in range(n) if u != v0 and D[u, v] <= tm - 1]
            ball_lt_sizes.append(len(ult))
            if ult:
                add_le([(("b", v), 1)] + [(("y", u), -1) for u in ult])
            else:
                up[idx[("b", v)]] = 0
        ule = [u for u in range(n) if u != v0 and D[u, v] <= tm]
        ball_le_sizes.append(len(ule))
        if ule:
            add_le([(("c", v), 1)] + [(("y", u), -1) for u in ule])
        else:
            up[idx[("c", v)]] = 0
        for u in G[v]:
            if TM[u] == tm - 1:
                add_le([(("s", u), 1), (("s", v), -1), (("c", v), -1)])
                add_le([(("s", u), 1), (("z", v), -1), (("b", v), -1)])
    c = np.zeros(nv)
    for u in range(n):
        if u != v0:
            c[idx[("y", u)]] = w
    for v in range(n):
        c[idx[("z", v)]] = 1.0
    A = coo_matrix((vals, (rows, cols)), shape=(len(ub), nv)).tocsr()
    stats = dict(
        nvars=nv, ncons=len(ub), nnz=int(A.nnz),
        mean_ball_lt=float(np.mean(ball_lt_sizes)) if ball_lt_sizes else 0.0,
        mean_ball_le=float(np.mean(ball_le_sizes)) if ball_le_sizes else 0.0,
        max_tm=int(TM.max()), mean_tm=float(TM.mean()))
    return c, A, np.array(ub, float), lb, up, idx, stats


def build_time_expanded(G, v0, w):
    """Time-expanded MIP compared in Sec. 6.3 (one-sided inequalities).

    Variables ``y_v`` and ``x_W(v, t)``, ``x_M(v, t)``, ``x_{M+}(v, t)``
    for ``t = 0..T``, ``T = max_v T_M(v)``, plus damage ``z_v``.  Only
    the inequalities that bind under minimization are imposed (an upper
    bound for ``x_W``, lower bounds for ``x_M``/``x_{M+}``).
    """
    n = G.number_of_nodes()
    D = dist_matrix(G)
    TM = D[v0]
    T = int(TM.max())
    idx = {}

    def var(k):
        idx[k] = len(idx)
        return idx[k]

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
    lb, up = np.zeros(nv), np.ones(nv)
    rows, cols, vals, ub = [], [], [], []

    def add_le(terms, rhs=0.0):
        r = len(ub)
        for k, cf in terms:
            rows.append(r)
            cols.append(idx[k])
            vals.append(cf)
        ub.append(rhs)

    closed = {v: [v] + list(G[v]) for v in range(n)}
    for v in range(n):
        if v == v0:
            up[idx[("W", v, 0)]] = 0
            lb[idx[("M", v, 0)]] = 1
            lb[idx[("P", v, 0)]] = 1
        else:
            add_le([(("W", v, 0), 1), (("y", v), -1)])
            add_le([(("y", v), 1), (("W", v, 0), -1)])
            up[idx[("M", v, 0)]] = 0
            up[idx[("P", v, 0)]] = 0
    for t in range(T):
        for v in range(n):
            nb = closed[v]
            add_le([(("W", v, t + 1), 1)]
                   + [(("W", u, t), -1) for u in nb])
            for u in nb:
                add_le([(("M", u, t), 1), (("W", v, t), -1),
                        (("P", v, t + 1), -1)])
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
    A = coo_matrix((vals, (rows, cols)), shape=(len(ub), nv)).tocsr()
    stats = dict(nvars=nv, ncons=len(ub), nnz=int(A.nnz), T=T,
                 max_tm=T, mean_tm=float(TM.mean()))
    return c, A, np.array(ub, float), lb, up, idx, stats


def build_mvcrs(G, v0, w):
    """MVCRS MIP used in Sec. 6.4: ``r_v >= r_u - y_v`` on each edge."""
    comp = sorted(nx.node_connected_component(G, v0))
    idx = {}
    for u in comp:
        idx[("y", u)] = len(idx)
    for u in comp:
        idx[("r", u)] = len(idx)
    nv = len(idx)
    lb, up = np.zeros(nv), np.ones(nv)
    lb[idx[("r", v0)]] = 1
    up[idx[("y", v0)]] = 0
    rows, cols, vals, ub = [], [], [], []
    in_comp = set(comp)
    for a, b in G.edges():
        if a not in in_comp or b not in in_comp:
            continue
        for u, v in ((a, b), (b, a)):
            r = len(ub)
            rows += [r, r, r]
            cols += [idx[("r", u)], idx[("r", v)], idx[("y", v)]]
            vals += [1, -1, -1]
            ub.append(0.0)
    c = np.zeros(nv)
    for u in comp:
        c[idx[("y", u)]] = w
        c[idx[("r", u)]] = 1.0
    A = coo_matrix((vals, (rows, cols)), shape=(len(ub), nv)).tocsr()
    stats = dict(nvars=nv, ncons=len(ub), nnz=int(A.nnz))
    return c, A, np.array(ub, float), lb, up, idx, stats


BUILDERS = {
    "static": build_static,
    "time-expanded": build_time_expanded,
    "mvcrs": build_mvcrs,
}


def solve_model(G, v0, w, formulation, time_limit, lp=False):
    """Build and solve one model with the original solver options.

    Only ``time_limit`` is passed to SciPy ``milp`` (``mip_rel_gap``
    keeps its default), as in Sec. 6.1.  With ``lp=True`` the LP
    relaxation is solved instead (integrality dropped).
    """
    t0 = time.time()
    c, A, ub, lb, up, idx, stats = BUILDERS[formulation](G, v0, w)
    build_time = time.time() - t0
    integrality = np.zeros(len(c)) if lp else np.ones(len(c))
    t1 = time.time()
    res = milp(c, constraints=[LinearConstraint(A, -np.inf, ub)],
               integrality=integrality, bounds=Bounds(lb, up),
               options=dict(time_limit=float(time_limit), disp=False))
    solve_time = time.time() - t1
    out = dict(
        formulation=formulation, lp=lp, build_time=build_time,
        solve_time=solve_time, total_time=time.time() - t0,
        time=time.time() - t0, status=int(res.status),
        optimal=bool(res.status == 0),
        cost=(float(res.fun) if res.fun is not None else None),
        mip_gap=(float(res.mip_gap)
                 if getattr(res, "mip_gap", None) is not None else None),
        dual_bound=(float(res.mip_dual_bound)
                    if getattr(res, "mip_dual_bound", None) is not None
                    else None),
        node_count=(int(res.mip_node_count)
                    if getattr(res, "mip_node_count", None) is not None
                    else None),
        **stats)
    if res.x is not None and not lp:
        placement = sorted(u for u in range(G.number_of_nodes())
                           if u != v0 and ("y", u) in idx
                           and res.x[idx[("y", u)]] > 0.5)
        out["placement"] = placement
        out["k"] = len(placement)
    else:
        out["placement"] = None
        out["k"] = None
    return out
