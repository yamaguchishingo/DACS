#!/usr/bin/env python3
"""H2/H3 k-cap sensitivity (Secs. 6.5 and 6.6 additions).

Variants (prefix-best by true Lemma-2 cost, ties -> smallest k):
  base     : global centrality order, k <= 3*deg(v0)+5   (paper)
  capN     : global centrality order, k <= |V|-1 (all candidates)
  near2    : candidates with 1<=T_M<=2, same order rule, k <= |cand|
  near3    : candidates with 1<=T_M<=3, same order rule, k <= |cand|
  near2cap : near2 candidates, k <= 3*deg(v0)+5
  near3cap : near3 candidates, k <= 3*deg(v0)+5

Instances / references (optimal costs NOT recomputed):
  testbed : Sec. 6.6 heuristics set, 2 graphs x 30 stratified sources
            x w in {1.5,3,10} = 180; reference = main.csv cost_dacs
            (all proven optimal). H2/H3 order ties by (T_M, label),
            exact betweenness (notebook h_topk).
  large   : Sec. 6.5 addition, 4 classes x n_nominal {500,1000,2000}
            x 5 seeds x w in {1.5,3,10} = 180; reference =
            results/heuristics_large.csv from run_heuristics_large.py
            (mip_cost if proven, else mip_dual_bound, as in the
            paper's gap definition). Run that script first.
            H2 ties by (T_M,label); H3 betweenness k=200, seed 0,
            ties by label (synthetic/dacs/heuristics.py).
"""
import csv
import json
import math
import os
import sys
import time

import networkx as nx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))  # repository root
sys.path.insert(0, os.path.join(REPO, "synthetic"))
from dacs import Evaluator, gen_graph, seed_for, source_maxdeg  # noqa: E402

OUT = os.path.join(HERE, "results")
INF = float("inf")


def cost_curve(ev, order, w):
    """costs[k], dmgs[k] for prefix order[:k], k=0..len(order)."""
    costs = np.empty(len(order) + 1)
    dmgs = np.empty(len(order) + 1, dtype=int)
    TW = np.full(ev.n, INF)
    rows, cols = ev._rows_p, ev._cols_p
    TM = ev.TM
    for k in range(len(order) + 1):
        if k:
            np.minimum(TW, ev.D[order[k - 1]], out=TW)
        ok = TW[cols] >= TM[rows]
        c3 = np.bincount(rows[ok], minlength=ev.n) > 0
        dmg = int((ev.reachable & (TM <= TW) & c3).sum())
        # v0: reachable, TM=0<=TW, but may lack predecessors; force it.
        if not c3[ev.v0]:
            dmg += 1
        dmgs[k] = dmg
        costs[k] = w * k + dmg
    return costs, dmgs


def best_prefix(costs, dmgs, kmax):
    kmax = min(kmax, len(costs) - 1)
    k = int(np.argmin(costs[:kmax + 1]))  # first min = smallest k
    return k, float(costs[k]), int(dmgs[k])


def variants_for(ev, G, v0, w, scores, tie_by_distance):
    """scores: dict method -> array. Returns rows per (method, variant)."""
    cand = [u for u in range(ev.n) if u != v0 and ev.reachable[u]]
    kmax0 = 3 * G.degree(v0) + 5
    out = []
    for method, score in scores.items():
        if tie_by_distance:
            key = lambda u: (-score[u], ev.TM[u], u)  # noqa: E731
        else:
            key = lambda u: (-score[u], u)  # noqa: E731
        orders = {
            "global": sorted(cand, key=key),
            "near2": sorted([u for u in cand if ev.TM[u] <= 2], key=key),
            "near3": sorted([u for u in cand if ev.TM[u] <= 3], key=key),
        }
        curves = {name: cost_curve(ev, order, w)
                  for name, order in orders.items()}
        spec = [("base", "global", kmax0),
                ("capN", "global", ev.n),
                ("near2", "near2", ev.n),
                ("near3", "near3", ev.n),
                ("near2cap", "near2", kmax0),
                ("near3cap", "near3", kmax0)]
        for variant, oname, kmax in spec:
            costs, dmgs = curves[oname]
            k, c, dmg = best_prefix(costs, dmgs, kmax)
            order = orders[oname]
            out.append(dict(method=method, variant=variant, k=k, cost=c,
                            damage=dmg, kmax0=kmax0, ncand=len(order),
                            med_hop=(float(np.median(ev.TM[order[:k]]))
                                     if k else None)))
    return out


# ---------------- testbed ----------------
def testbed_graphs():
    snap = json.load(open(os.path.join(REPO, "results/iotlab_nodes.json")))
    items = snap["items"]
    site_archi = {"grenoble": ("m3:at86rf231", "a8:at86rf231"),
                  "lille": ("m3:at86rf231",)}
    excl = {"Absent", "Suspected", "Dead"}
    cand = [x for x in items
            if x["archi"] in site_archi.get(x["site"], ())]
    graphs = {}
    for site, r in [("grenoble", 3.0), ("lille", 4.0)]:
        rows = sorted([x for x in cand if x["site"] == site
                       and x["state"] not in excl],
                      key=lambda x: x["network_address"])
        xyz = np.array([[float(q[k]) for k in "xyz"] for q in rows])
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        G = nx.Graph()
        G.add_nodes_from(range(len(rows)))
        G.add_edges_from(zip(*np.nonzero(np.triu(d <= r + 1e-9, 1))))
        H = G.subgraph(max(nx.connected_components(G), key=len))
        H = nx.convert_node_labels_to_integers(H, ordering="sorted")
        graphs[f"{site} r={r:g}m"] = H
    return graphs


def stratified_sources(G, k):
    order = sorted(range(G.number_of_nodes()),
                   key=lambda v: (G.degree(v), v))
    idx = np.linspace(0, len(order) - 1, k).round().astype(int)
    return [order[i] for i in idx]


def run_testbed():
    main = {}
    with open(os.path.join(REPO, "results/full/main.csv")) as f:
        for r in csv.DictReader(f):
            main[(r["graph"], int(r["source"]), float(r["w"]))] = r
    rows = []
    for name, G in testbed_graphs().items():
        print(name, G.number_of_nodes(), G.number_of_edges(), flush=True)
        bc = nx.betweenness_centrality(G)
        deg = np.array([G.degree(u) for u in range(G.number_of_nodes())],
                       dtype=float)
        bca = np.array([bc[u] for u in range(G.number_of_nodes())])
        for v0 in stratified_sources(G, 30):
            ev = Evaluator(G, v0)
            for w in (1.5, 3.0, 10.0):
                ref = main[(name, v0, w)]
                assert ref["optimal"] == "True"
                ref_cost = float(ref["cost_dacs"])
                for r in variants_for(ev, G, v0, w,
                                      {"H2": deg, "H3": bca},
                                      tie_by_distance=True):
                    rows.append(dict(dataset="testbed", graph=name,
                                     cls=name.split()[0], n_nominal="",
                                     n=G.number_of_nodes(), seed_index="",
                                     source=v0, deg_v0=G.degree(v0), w=w,
                                     ref_cost=ref_cost, ref_proven=1, **r,
                                     gap=r["cost"] / ref_cost - 1))
    return rows


# ---------------- large synthetic ----------------
def run_large():
    ref = {}
    path = os.path.join(HERE, "results", "heuristics_large.csv")
    with open(path) as f:
        for r in csv.DictReader(f):
            ref[(r["cls"], int(r["n_nominal"]), int(r["seed_index"]),
                 float(r["w"]))] = r
    rows = []
    for cls in ("RGG", "ER", "BA", "WS"):
        for n_nom in (500, 1000, 2000):
            for s in range(5):
                seed = seed_for("revision-heuristics-large", n_nom, s)
                G = gen_graph(cls, n_nom, 6, seed)
                v0 = source_maxdeg(G)
                ev = Evaluator(G, v0)
                deg = np.array([G.degree(u)
                                for u in range(G.number_of_nodes())],
                               dtype=float)
                bc = nx.betweenness_centrality(G, k=200, seed=0)
                bca = np.array([bc[u]
                                for u in range(G.number_of_nodes())])
                for w in (1.5, 3.0, 10.0):
                    r0 = ref[(cls, n_nom, s, w)]
                    assert int(r0["n"]) == G.number_of_nodes()
                    assert int(r0["m"]) == G.number_of_edges()
                    assert int(r0["v0"]) == v0
                    proven = r0["mip_optimal"] == "True"
                    ref_cost = float(r0["mip_cost"] if proven
                                     else r0["mip_dual_bound"])
                    # H2 distance ties, H3 label ties: run separately
                    got = (variants_for(ev, G, v0, w, {"H2": deg}, True)
                           + variants_for(ev, G, v0, w, {"H3": bca}, False))
                    for r in got:
                        rows.append(dict(
                            dataset="large", graph=cls, cls=cls,
                            n_nominal=n_nom, n=G.number_of_nodes(),
                            seed_index=s, source=v0, deg_v0=G.degree(v0),
                            w=w, ref_cost=ref_cost,
                            ref_proven=int(proven), **r,
                            gap=r["cost"] / ref_cost - 1))
                print(cls, n_nom, s, "n=", G.number_of_nodes(),
                      flush=True)
    return rows


def validate(rows):
    """Baseline must reproduce existing gaps/costs exactly."""
    msgs = []
    # testbed vs heuristics_v2.csv
    old = {}
    with open(os.path.join(REPO, "results/full/heuristics_v2.csv")) as f:
        for r in csv.DictReader(f):
            old[(r["graph"], int(r["source"]), float(r["w"]),
                 r["method"])] = float(r["gap"])
    bad = [r for r in rows if r["dataset"] == "testbed"
           and r["variant"] == "base"
           and abs(r["gap"] - old[(r["graph"], r["source"], r["w"],
                                   r["method"])]) > 1e-9]
    msgs.append(f"testbed base vs heuristics_v2.csv: "
                f"{360 - len(bad)}/360 match")
    # large vs heuristics_large.csv H*_cost
    ref = {}
    path = os.path.join(HERE, "results", "heuristics_large.csv")
    with open(path) as f:
        for r in csv.DictReader(f):
            ref[(r["cls"], int(r["n_nominal"]), int(r["seed_index"]),
                 float(r["w"]))] = r
    bad = []
    for r in rows:
        if r["dataset"] == "large" and r["variant"] == "base":
            oc = float(ref[(r["cls"], r["n_nominal"], r["seed_index"],
                            r["w"])][f"{r['method']}_cost"])
            if abs(r["cost"] - oc) > 1e-9:
                bad.append((r, oc))
    msgs.append(f"large base vs heuristics_large.csv costs: "
                f"{360 - len(bad)}/360 match")
    return msgs


def print_mean_gaps(rows):
    """Mean gap (%) by dataset, n_nominal, method, and variant.

    These are the averages reported in the paper (e.g. 294.5% for
    large, n_nominal=2000, H2, capN; 65.4% for testbed, H2, near2).
    """
    groups = {}
    for r in rows:
        key = (r["dataset"], r["n_nominal"], r["method"], r["variant"])
        groups.setdefault(key, []).append(r["gap"])
    print("\nMean gap (%) by dataset, n_nominal, method, variant:")
    print(f"{'dataset':<8} {'n_nominal':>9} {'method':<6} "
          f"{'variant':<9} {'count':>5} {'mean gap (%)':>12}")
    for (dataset, n_nominal, method, variant), gaps in sorted(
            groups.items(),
            key=lambda kv: (kv[0][0], kv[0][1] or 0, kv[0][2],
                            kv[0][3])):
        print(f"{dataset:<8} {str(n_nominal or '-'):>9} {method:<6} "
              f"{variant:<9} {len(gaps):>5} "
              f"{100 * sum(gaps) / len(gaps):>12.1f}")


def main():
    t0 = time.time()
    rows = run_testbed() + run_large()
    fields = ["dataset", "graph", "cls", "n_nominal", "n", "seed_index",
              "source", "deg_v0", "w", "method", "variant", "k", "cost",
              "damage", "kmax0", "ncand", "med_hop", "ref_cost",
              "ref_proven", "gap"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "kcap_results.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        wr.writerows(rows)
    for m in validate(rows):
        print(m)
    print_mean_gaps(rows)
    print(f"{len(rows)} rows, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
