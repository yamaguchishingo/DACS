#!/usr/bin/env python3
"""Sec. 6.3, Tables 7-9 / Fig. 4. 4 classes, n in {50, ..., 2000},
d in {4, 8, 16}, w in {0.5, 1.5, 3, 10}, s=0..29, seed 1000n+s:
8,640 instances, 600 s each; timeouts recorded at the limit.
177 hit the limit in the paper run, so a full rerun takes days.
Notebook quirks kept: seed reused across class/d/w; a cell whose
30 seeds all time out skips larger n ("dead" rule, never triggered
in the paper run; --no-dead-skip disables); --include-grid adds the
unreported grid class (720 instances)."""

import argparse

from common import (CLASSES, CsvResume, make_instance, parse_args,
                    placement_str, seed_for, simulator_cost)
from mip_models import solve_model

FIELDS = ["cls", "d", "w", "n_nominal", "n", "m", "seed_index", "seed",
          "v0", "deg_v0", "time", "total_time", "build_time", "solve_time",
          "timeout", "optimal", "status", "mip_gap", "dual_bound",
          "node_count", "nvars", "ncons", "nnz", "cost", "cost_sim",
          "k", "damage", "placement"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--include-grid", action="store_true",
                        help="also run the (unreported) grid class")
    parser.add_argument("--no-dead-skip", action="store_true",
                        help="disable the notebook's dead-cell skipping")
    args = parse_args(parser, "scalability.csv", default_time_limit=600.0)

    if args.smoke:
        classes, sizes, degs, ws, seeds = (["RGG", "BA"], [50, 100], [4],
                                           [3.0], range(2))
    else:
        classes = CLASSES + (["GRID"] if args.include_grid else [])
        sizes = [50, 100, 200, 500, 1000, 2000]
        degs, ws, seeds = [4, 8, 16], [0.5, 1.5, 3.0, 10.0], range(30)
    seeds = list(seeds)

    with CsvResume(args.out, FIELDS,
                   ["cls", "d", "w", "n_nominal", "seed_index"]) as out:
        done_rows = {(r["cls"], float(r["d"]), float(r["w"]),
                      int(r["n_nominal"]), int(r["seed_index"])): r
                     for r in out.rows}
        total = sum(len(sizes) * len(ws) * len(seeds)
                    * (1 if c == "GRID" else len(degs)) for c in classes)
        i = 0
        for cls in classes:
            for d in ([4] if cls == "GRID" else degs):
                for w in ws:
                    dead = False
                    for n in sizes:
                        cell_timeouts = []
                        for s in seeds:
                            i += 1
                            key = (cls, float(d), float(w), n, s)
                            if key in done_rows:
                                cell_timeouts.append(
                                    str(done_rows[key]["timeout"])
                                    in ("True", "1"))
                                continue
                            if dead and not args.no_dead_skip:
                                continue
                            seed = seed_for("6.3", n, s)
                            G, v0 = make_instance(cls, n, d, seed)
                            r = solve_model(G, v0, w, "static",
                                            args.time_limit)
                            cost_sim, damage = simulator_cost(
                                G, v0, r["placement"], w)
                            timeout = not r["optimal"]
                            cell_timeouts.append(timeout)
                            row = dict(
                                cls=cls, d=d, w=w, n_nominal=n,
                                n=G.number_of_nodes(),
                                m=G.number_of_edges(), seed_index=s,
                                seed=seed, v0=v0, deg_v0=G.degree(v0),
                                time=(args.time_limit if timeout
                                      else r["total_time"]),
                                total_time=r["total_time"],
                                build_time=r["build_time"],
                                solve_time=r["solve_time"],
                                timeout=timeout, optimal=r["optimal"],
                                status=r["status"], mip_gap=r["mip_gap"],
                                dual_bound=r["dual_bound"],
                                node_count=r["node_count"],
                                nvars=r["nvars"], ncons=r["ncons"],
                                nnz=r["nnz"], cost=r["cost"],
                                cost_sim=cost_sim, k=r["k"],
                                damage=damage,
                                placement=placement_str(r["placement"]))
                            out.add(row)
                            print(f"[{i}/{total}] {cls} d={d} w={w} n={n} "
                                  f"s={s} cost={r['cost']} k={r['k']} "
                                  f"damage={damage} optimal={r['optimal']} "
                                  f"t={r['total_time']:.2f}s", flush=True)
                        if (len(cell_timeouts) == len(seeds)
                                and all(cell_timeouts)):
                            dead = True
                            print(f"[dead] {cls} d={d} w={w}: all seeds "
                                  f"timed out at n={n}; larger n skipped "
                                  f"(unless --no-dead-skip)", flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
