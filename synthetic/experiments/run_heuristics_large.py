#!/usr/bin/env python3
"""Sec. 6.5 addition. 4 classes, n in {500, 1000, 2000}, d=6,
w in {1.5, 3, 10}, s=0..4, seed 310000 + 1000n + s: 180 instances.
MIP reference 60 s; mip_dual_bound recorded for gaps where optimality
is not proved. H2/H3/H5 conditions as in dacs/heuristics.py.
Times are total times (see there)."""

import argparse

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from dacs import run_heuristics
from mip_models import solve_model

FIELDS = (["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
           "deg_v0", "w", "precomp_time", "mip_cost", "mip_cost_sim",
           "mip_k", "mip_damage", "mip_placement", "mip_optimal",
           "mip_gap", "mip_dual_bound", "mip_time", "mip_node_count"]
          + [f"{m}_{c}" for m in ["H0", "H1", "H2", "H3", "H4", "H5"]
             for c in ["k", "damage", "cost", "time", "method_time",
                       "total_time", "placement"]]
          + ["H5_init_name", "H5_init_time"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "heuristics_large.csv",
                      default_time_limit=60.0)
    if args.smoke:
        classes, sizes, ws, seeds = ["RGG"], [500], [3.0], range(1)
    else:
        classes, sizes = CLASSES, [500, 1000, 2000]
        ws, seeds = [1.5, 3.0, 10.0], range(5)
    total = len(classes) * len(sizes) * len(list(seeds)) * len(ws)
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "n_nominal", "seed_index", "w"]) as out:
        for cls in classes:
            for n in sizes:
                for s in seeds:
                    seed = seed_for("revision-heuristics-large", n, s)
                    G = v0 = None
                    for w in ws:
                        i += 1
                        if out.done(dict(cls=cls, n_nominal=n,
                                         seed_index=s, w=w)):
                            continue
                        if G is None:
                            G, v0 = make_instance(cls, n, 6, seed)
                        mip = solve_model(G, v0, w, "static",
                                          args.time_limit)
                        mip_cost_sim, mip_damage = simulator_cost(
                            G, v0, mip["placement"], w)
                        hs = run_heuristics(
                            G, v0, w, h2_tie="distance", betweenness_k=200,
                            annealing_rng="python",
                            annealing_seed=0,
                            annealing_iters=3000)
                        row = dict(
                            cls=cls, n_nominal=n, n=G.number_of_nodes(),
                            m=G.number_of_edges(), d=6, seed_index=s,
                            seed=seed, v0=v0, deg_v0=G.degree(v0), w=w,
                            precomp_time=hs["H0"]["precomp_time"],
                            H5_init_name=hs["H5"]["init_name"],
                            H5_init_time=hs["H5"]["init_time"],
                            mip_cost=mip["cost"],
                            mip_cost_sim=mip_cost_sim, mip_k=mip["k"],
                            mip_damage=mip_damage,
                            mip_placement=placement_str(mip["placement"]),
                            mip_optimal=mip["optimal"],
                            mip_gap=mip["mip_gap"],
                            mip_dual_bound=mip["dual_bound"],
                            mip_time=mip["total_time"],
                            mip_node_count=mip["node_count"])
                        for method, h in hs.items():
                            row[f"{method}_k"] = h["k"]
                            row[f"{method}_damage"] = h["damage"]
                            row[f"{method}_cost"] = h["cost"]
                            row[f"{method}_time"] = h["total_time"]
                            row[f"{method}_method_time"] = h["method_time"]
                            row[f"{method}_total_time"] = h["total_time"]
                            row[f"{method}_placement"] = placement_str(
                                h["placement"])
                        out.add(row)
                        print(f"[{i}/{total}] {cls} n={n} s={s} w={w} "
                              f"mip={mip['cost']} (k={mip['k']}, "
                              f"damage={mip_damage}) "
                              f"optimal={mip['optimal']} "
                              f"t={mip['total_time']:.1f}s "
                              f"H4={hs['H4']['cost']:g} "
                              f"H5={hs['H5']['cost']:g}", flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
