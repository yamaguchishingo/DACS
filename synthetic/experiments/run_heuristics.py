#!/usr/bin/env python3
"""Sec. 6.5, Table 11. 4 classes, n in {60, 100, 200}, d=6,
w in {1.5, 3, 10}, s=0..29, seed 31000+s (no class/n in the seed,
as in the notebook): 1,080 instances. One row per (instance, method);
MIP reference 600 s, gap = cost / mip_cost - 1. H2/H3/H5 conditions
as in dacs/heuristics.py. Times are total times (see there).
H3b and the set-cover instances are not included."""

import argparse

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from dacs import run_heuristics
from mip_models import solve_model

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "deg_v0", "w", "method", "k", "damage", "cost", "cost_sim",
          "placement", "time", "method_time", "total_time",
          "precomp_time", "mip_cost", "mip_k", "mip_damage",
          "mip_optimal", "mip_time", "gap"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "heuristics.csv", default_time_limit=600.0)
    if args.smoke:
        classes, sizes, ws, seeds = ["RGG"], [60], [3.0], range(2)
    else:
        classes, sizes = CLASSES, [60, 100, 200]
        ws, seeds = [1.5, 3.0, 10.0], range(30)
    total = len(classes) * len(sizes) * len(list(seeds)) * len(ws)
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "n_nominal", "seed_index", "w", "method"]) as out:
        for cls in classes:
            for n in sizes:
                for s in seeds:
                    seed = seed_for("6.5", n, s)
                    G = v0 = None
                    for w in ws:
                        i += 1
                        if out.done(dict(cls=cls, n_nominal=n, seed_index=s,
                                         w=w, method="H5")):
                            continue
                        if G is None:
                            G, v0 = make_instance(cls, n, 6, seed)
                        mip = solve_model(G, v0, w, "static",
                                          args.time_limit)
                        _, mip_damage = simulator_cost(
                            G, v0, mip["placement"], w)
                        hs = run_heuristics(
                            G, v0, w, h2_tie="distance",
                            betweenness_k=min(G.number_of_nodes(), 200),
                            annealing_rng="python", annealing_seed=0,
                            annealing_iters=3000)
                        for method in ["H0", "H1", "H2", "H3", "H4", "H5"]:
                            h = hs[method]
                            cost_sim, damage = simulator_cost(
                                G, v0, h["placement"], w)
                            out.add(dict(
                                cls=cls, n_nominal=n,
                                n=G.number_of_nodes(),
                                m=G.number_of_edges(), d=6, seed_index=s,
                                seed=seed, v0=v0, deg_v0=G.degree(v0), w=w,
                                method=method, k=h["k"], damage=damage,
                                cost=h["cost"], cost_sim=cost_sim,
                                placement=placement_str(h["placement"]),
                                time=h["total_time"],
                                method_time=h["method_time"],
                                total_time=h["total_time"],
                                precomp_time=h["precomp_time"],
                                mip_cost=mip["cost"],
                                mip_k=mip["k"], mip_damage=mip_damage,
                                mip_optimal=mip["optimal"],
                                mip_time=mip["total_time"],
                                gap=(h["cost"] / mip["cost"] - 1
                                     if mip["cost"] else None)))
                        print(f"[{i}/{total}] {cls} n={n} s={s} w={w} "
                              f"mip={mip['cost']} (k={mip['k']}, "
                              f"damage={mip_damage}) "
                              + " ".join(f"{m}={hs[m]['cost']:g}"
                                         for m in
                                         ["H1", "H2", "H3", "H4", "H5"]),
                              flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
