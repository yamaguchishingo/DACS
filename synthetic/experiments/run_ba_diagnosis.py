#!/usr/bin/env python3
"""Sec. 6.3 addition: BA timeouts. n=1000, 4 classes, 5 seeds,
(d, w) = (16, 10) seed 910000+s and (8, 3) seed 920000+s, 60 s.
Records T_M and L1 ball-size statistics, model size, MIP result,
and the LP relaxation value."""

import argparse

import numpy as np

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from mip_models import dist_matrix, solve_model

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "deg_v0", "w", "max_deg", "mean_deg", "max_tm", "mean_tm",
          "frac_tm_le2", "mean_ball_lt", "mean_ball_le", "nvars",
          "ncons", "nnz", "mip_cost", "mip_cost_sim", "mip_k",
          "mip_damage", "mip_placement", "mip_optimal", "mip_gap",
          "mip_dual_bound", "mip_time", "mip_build_time", "mip_node_count",
          "lp_value", "lp_time", "lp_gap"]


def stats_row(cls, n, d, seed, s, w, time_limit):
    G, v0 = make_instance(cls, n, d, seed)
    degs = np.array([deg for _, deg in G.degree()])
    TM = dist_matrix(G)[v0]
    mip = solve_model(G, v0, w, "static", time_limit)
    lp = solve_model(G, v0, w, "static", time_limit, lp=True)
    cost_sim, damage = simulator_cost(G, v0, mip["placement"], w)
    return dict(
        cls=cls, n_nominal=n, n=G.number_of_nodes(),
        m=G.number_of_edges(), d=d, seed_index=s, seed=seed, v0=v0,
        deg_v0=int(degs[v0]), w=w, max_deg=int(degs.max()),
        mean_deg=float(degs.mean()), max_tm=int(TM.max()),
        mean_tm=float(TM.mean()), frac_tm_le2=float((TM <= 2).mean()),
        mean_ball_lt=mip.get("mean_ball_lt"),
        mean_ball_le=mip.get("mean_ball_le"), nvars=mip["nvars"],
        ncons=mip["ncons"], nnz=mip["nnz"], mip_cost=mip["cost"],
        mip_cost_sim=cost_sim, mip_k=mip["k"], mip_damage=damage,
        mip_placement=placement_str(mip["placement"]),
        mip_optimal=mip["optimal"], mip_gap=mip["mip_gap"],
        mip_dual_bound=mip["dual_bound"], mip_time=mip["total_time"],
        mip_build_time=mip["build_time"],
        mip_node_count=mip["node_count"], lp_value=lp["cost"],
        lp_time=lp["total_time"],
        lp_gap=((mip["cost"] - lp["cost"]) / mip["cost"]
                if mip["cost"] and lp["cost"] is not None else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "ba_diagnosis.csv", default_time_limit=60.0)
    settings = ([(16, 10.0, "revision-ba-diagnosis"),
                 (8, 3.0, "revision-ba-contrast")]
                if not args.smoke else
                [(8, 3.0, "revision-ba-contrast")])
    classes = ["BA"] if args.smoke else CLASSES
    seeds = range(1) if args.smoke else range(5)
    n = 200 if args.smoke else 1000
    total = len(settings) * len(classes) * len(list(seeds))
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "d", "seed_index"]) as out:
        for d, w, experiment in settings:
            for cls in classes:
                for s in seeds:
                    i += 1
                    if out.done(dict(cls=cls, d=d, seed_index=s)):
                        continue
                    seed = seed_for(experiment, n, s)
                    row = stats_row(cls, n, d, seed, s, w, args.time_limit)
                    out.add(row)
                    print(f"[{i}/{total}] {cls} n={n} d={d} w={w} s={s} "
                          f"deg_v0={row['deg_v0']} max_tm={row['max_tm']} "
                          f"nnz={row['nnz']} cost={row['mip_cost']} "
                          f"k={row['mip_k']} damage={row['mip_damage']} "
                          f"optimal={row['mip_optimal']} "
                          f"t={row['mip_time']:.1f}s "
                          f"lp={row['lp_value']}", flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
