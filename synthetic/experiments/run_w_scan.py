#!/usr/bin/env python3
"""Sec. 6.4, Fig. 6. 4 classes, n=100, d=6, s=0..29, seed 9000+s,
42 w values in [0.25, 10]: 5,040 instances, 600 s. Cost of N(v0)
recorded next to the optimum."""

import argparse

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from mip_models import solve_model

# 0.25..0.90 by 0.05, 0.95..1.06 by 0.01, 1.1..2.0 by 0.1,
# then 2.5, 3, 4, 5, 7, 10 (42 values, as generated in the notebook:
# np.arange(0.95, 1.06, 0.01) includes 1.06 by floating-point rounding).
W_VALUES = ([round(0.25 + 0.05 * i, 2) for i in range(14)]
            + [round(0.95 + 0.01 * i, 2) for i in range(12)]
            + [round(1.1 + 0.1 * i, 2) for i in range(10)]
            + [2.5, 3.0, 4.0, 5.0, 7.0, 10.0])

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "deg_v0", "w", "cost", "cost_sim", "k", "damage", "placement",
          "nbr_cost", "nbr_is_opt", "thm1_ok", "optimal", "time"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "w_scan.csv", default_time_limit=600.0)
    if args.smoke:
        classes, ws, seeds = ["RGG"], [0.5, 1.0, 1.01, 3.0], range(2)
    else:
        classes, ws, seeds = CLASSES, W_VALUES, range(30)
    assert len(W_VALUES) == 42
    total = len(classes) * len(list(seeds)) * len(ws)
    i = 0
    with CsvResume(args.out, FIELDS, ["cls", "seed_index", "w"]) as out:
        for cls in classes:
            for s in seeds:
                seed = seed_for("w-scan", 100, s)
                G = v0 = None
                for w in ws:
                    i += 1
                    if out.done(dict(cls=cls, seed_index=s, w=w)):
                        continue
                    if G is None:
                        G, v0 = make_instance(cls, 100, 6, seed)
                    r = solve_model(G, v0, w, "static", args.time_limit)
                    cost_sim, damage = simulator_cost(
                        G, v0, r["placement"], w)
                    nbr_cost, _ = simulator_cost(
                        G, v0, sorted(G[v0]), w)
                    out.add(dict(
                        cls=cls, n_nominal=100, n=G.number_of_nodes(),
                        m=G.number_of_edges(), d=6, seed_index=s, seed=seed,
                        v0=v0, deg_v0=G.degree(v0), w=w, cost=r["cost"],
                        cost_sim=cost_sim, k=r["k"], damage=damage,
                        placement=placement_str(r["placement"]),
                        nbr_cost=nbr_cost,
                        nbr_is_opt=(r["cost"] is not None
                                    and nbr_cost <= r["cost"] + 1e-6),
                        thm1_ok=(abs(r["cost"] - (1 + w * G.degree(v0)))
                                 < 1e-6
                                 if w <= 1 and r["cost"] is not None
                                 else None),
                        optimal=r["optimal"], time=r["total_time"]))
                    print(f"[{i}/{total}] {cls} s={s} w={w} "
                          f"cost={r['cost']} k={r['k']} damage={damage} "
                          f"nbr_cost={nbr_cost} optimal={r['optimal']}",
                          flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
