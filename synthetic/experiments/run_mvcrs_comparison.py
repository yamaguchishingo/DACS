#!/usr/bin/env python3
"""Sec. 6.4, Table 10 / Fig. 5. 4 classes, n in {60, 100}, d=6,
9 w values, s=0..29, seed 5000+s (no class/n, as in the notebook):
2,160 instances. DACS and MVCRS both as MIPs, 600 s. rho = MVCRS/DACS."""

import argparse

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from dacs.solvers import mvcrs_cost
from mip_models import solve_model

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "deg_v0", "w", "cost_dacs", "cost_dacs_sim", "k_dacs",
          "damage_dacs", "placement_dacs", "optimal_dacs", "time_dacs",
          "cost_mvcrs", "cost_mvcrs_reach", "k_mvcrs", "reached_mvcrs",
          "placement_mvcrs", "optimal_mvcrs", "time_mvcrs", "rho",
          "optimal"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "mvcrs_comparison.csv",
                      default_time_limit=600.0)
    if args.smoke:
        classes, sizes, ws, seeds = ["RGG", "BA"], [60], [0.5, 3.0], range(2)
    else:
        classes, sizes = CLASSES, [60, 100]
        ws = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0]
        seeds = range(30)
    total = len(classes) * len(sizes) * len(list(seeds)) * len(ws)
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "n_nominal", "seed_index", "w"]) as out:
        for cls in classes:
            for n in sizes:
                for s in seeds:
                    seed = seed_for("6.4", n, s)
                    G = v0 = None
                    for w in ws:
                        i += 1
                        key = dict(cls=cls, n_nominal=n, seed_index=s, w=w)
                        if out.done(key):
                            continue
                        if G is None:
                            G, v0 = make_instance(cls, n, 6, seed)
                        a = solve_model(G, v0, w, "static", args.time_limit)
                        b = solve_model(G, v0, w, "mvcrs", args.time_limit)
                        cost_sim, damage = simulator_cost(
                            G, v0, a["placement"], w)
                        if b["placement"] is None:
                            cost_reach, reached = None, None
                        else:
                            cost_reach, reached_set = mvcrs_cost(
                                G, v0, b["placement"], w)
                            reached = len(reached_set)
                        rho = (b["cost"] / a["cost"]
                               if a["cost"] and b["cost"] else None)
                        out.add(dict(
                            cls=cls, n_nominal=n, n=G.number_of_nodes(),
                            m=G.number_of_edges(), d=6, seed_index=s,
                            seed=seed, v0=v0, deg_v0=G.degree(v0), w=w,
                            cost_dacs=a["cost"], cost_dacs_sim=cost_sim,
                            k_dacs=a["k"], damage_dacs=damage,
                            placement_dacs=placement_str(a["placement"]),
                            optimal_dacs=a["optimal"],
                            time_dacs=a["total_time"],
                            cost_mvcrs=b["cost"],
                            cost_mvcrs_reach=cost_reach, k_mvcrs=b["k"],
                            reached_mvcrs=reached,
                            placement_mvcrs=placement_str(b["placement"]),
                            optimal_mvcrs=b["optimal"],
                            time_mvcrs=b["total_time"], rho=rho,
                            optimal=bool(a["optimal"] and b["optimal"])))
                        print(f"[{i}/{total}] {cls} n={n} s={s} w={w} "
                              f"dacs={a['cost']} (k={a['k']}, "
                              f"damage={damage}) mvcrs={b['cost']} "
                              f"(k={b['k']}) rho={rho}", flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
