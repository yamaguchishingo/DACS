#!/usr/bin/env python3
"""Sec. 6.3 addition: static vs time-expanded MIP. 4 classes,
n in {100, 200, 500, 1000}, d=8, w in {1.5, 3, 10}, s=0..4,
seed 700000 + 1000n + s, both formulations, 60 s: 480 solves.
Each solve in a fresh child process; peak RSS from its ru_maxrss."""

import argparse
import json
import os
import subprocess
import sys
import time

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "deg_v0", "w", "formulation", "cost", "cost_sim", "k", "damage",
          "placement", "optimal", "status", "mip_gap", "dual_bound",
          "node_count", "nvars", "ncons", "nnz", "build_time",
          "solve_time", "total_time", "wall_time", "peak_rss_mb",
          "max_tm", "mean_tm"]


def worker(cls, n, d, seed, w, formulation, time_limit):
    import resource

    from mip_models import solve_model

    G, v0 = make_instance(cls, n, d, seed)
    r = solve_model(G, v0, w, formulation, time_limit)
    cost_sim, damage = simulator_cost(G, v0, r["placement"], w)
    row = dict(cls=cls, n_nominal=n, n=G.number_of_nodes(),
               m=G.number_of_edges(), d=d, seed=seed, v0=v0,
               deg_v0=G.degree(v0), w=w, formulation=formulation,
               cost=r["cost"], cost_sim=cost_sim, k=r["k"], damage=damage,
               placement=placement_str(r["placement"]),
               optimal=r["optimal"], status=r["status"],
               mip_gap=r["mip_gap"], dual_bound=r["dual_bound"],
               node_count=r["node_count"], nvars=r["nvars"],
               ncons=r["ncons"], nnz=r["nnz"],
               build_time=r["build_time"], solve_time=r["solve_time"],
               total_time=r["total_time"],
               peak_rss_mb=(resource.getrusage(resource.RUSAGE_SELF)
                            .ru_maxrss / 1024.0),
               max_tm=r.get("max_tm"), mean_tm=r.get("mean_tm"))
    print(json.dumps(row))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _, _, cls, n, d, seed, w, formulation, time_limit = sys.argv
        worker(cls, int(n), float(d), int(seed), float(w), formulation,
               float(time_limit))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "time_expanded_comparison.csv",
                      default_time_limit=60.0)
    if args.smoke:
        classes, sizes, ws, seeds = ["RGG"], [100], [3.0], range(1)
    else:
        classes, sizes = CLASSES, [100, 200, 500, 1000]
        ws, seeds = [1.5, 3.0, 10.0], range(5)
    total = len(classes) * len(sizes) * len(list(seeds)) * len(ws) * 2
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "n_nominal", "seed_index", "w",
                    "formulation"]) as out:
        for cls in classes:
            for n in sizes:
                for s in seeds:
                    seed = seed_for("revision-time-expanded", n, s)
                    for w in ws:
                        for formulation in ["static", "time-expanded"]:
                            i += 1
                            if out.done(dict(cls=cls, n_nominal=n,
                                             seed_index=s, w=w,
                                             formulation=formulation)):
                                continue
                            cmd = [sys.executable,
                                   os.path.abspath(__file__), "worker",
                                   cls, str(n), "8", str(seed), str(w),
                                   formulation, str(args.time_limit)]
                            t0 = time.time()
                            p = subprocess.run(cmd, capture_output=True,
                                               text=True)
                            if p.returncode != 0:
                                raise RuntimeError(
                                    f"worker failed: {cmd}\n{p.stderr[-2000:]}")
                            row = json.loads(
                                p.stdout.strip().splitlines()[-1])
                            row["seed_index"] = s
                            row["wall_time"] = time.time() - t0
                            out.add(row)
                            print(f"[{i}/{total}] {cls} n={n} s={s} w={w} "
                                  f"{formulation} cost={row['cost']} "
                                  f"k={row['k']} damage={row['damage']} "
                                  f"optimal={row['optimal']} "
                                  f"t={row['total_time']:.2f}s "
                                  f"rss={row['peak_rss_mb']:.0f}MB",
                                  flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
