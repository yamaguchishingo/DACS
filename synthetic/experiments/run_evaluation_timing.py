#!/usr/bin/env python3
"""Not in the paper (notebook "Exp B2"). Kept because generators.py
has its seed rule: 20000 + 1000n + s, s=0..4, d=6, classes plus grid.
Placements drawn with random.Random("B2|<class>|<n>|<s>")."""

import argparse
import random
import statistics
import time

from common import CsvResume, make_instance, parse_args, seed_for
from dacs import damage_static, simulate_damage
from dacs.evaluation import Evaluator

FIELDS = ["cls", "n_nominal", "n", "m", "d", "seed_index", "seed", "v0",
          "k", "evals", "mismatches", "t_sim", "t_static_py",
          "t_static_np", "t_build_np", "speedup_py", "speedup_np"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "evaluation_timing.csv")
    if args.smoke:
        classes, sizes, seeds, evals = ["RGG", "GRID"], [50], range(1), 3
    else:
        classes = ["RGG", "ER", "BA", "WS", "GRID"]
        sizes, seeds, evals = [50, 100, 200, 500, 1000, 2000], range(5), 10
    total = len(classes) * len(sizes) * len(list(seeds))
    i = 0
    with CsvResume(args.out, FIELDS,
                   ["cls", "n_nominal", "seed_index"]) as out:
        for cls in classes:
            for n in sizes:
                for s in seeds:
                    i += 1
                    if out.done(dict(cls=cls, n_nominal=n, seed_index=s)):
                        continue
                    seed = seed_for("eval-timing", n, s)
                    G, v0 = make_instance(cls, n, 6, seed)
                    t0 = time.perf_counter()
                    ev = Evaluator(G, v0)
                    t_build = time.perf_counter() - t0
                    rng = random.Random(f"B2|{cls.lower()}|{n}|{s}")
                    cand = [u for u in G if u != v0]
                    k = max(3, int(0.05 * G.number_of_nodes()))
                    ts, tp, tn, mism = [], [], [], 0
                    for _ in range(evals):
                        W = set(rng.sample(cand, min(k, len(cand))))
                        t0 = time.perf_counter()
                        s1 = simulate_damage(G, v0, W)
                        ts.append(time.perf_counter() - t0)
                        t0 = time.perf_counter()
                        s2 = damage_static(G, v0, W)
                        tp.append(time.perf_counter() - t0)
                        t0 = time.perf_counter()
                        s3 = ev.damage(W)
                        tn.append(time.perf_counter() - t0)
                        mism += (s1 != s2) or (s1 != s3)
                    t_sim = statistics.median(ts)
                    t_py = statistics.median(tp)
                    t_np = statistics.median(tn)
                    out.add(dict(
                        cls=cls, n_nominal=n, n=G.number_of_nodes(),
                        m=G.number_of_edges(), d=6, seed_index=s, seed=seed,
                        v0=v0, k=k, evals=evals, mismatches=int(mism),
                        t_sim=t_sim, t_static_py=t_py, t_static_np=t_np,
                        t_build_np=t_build,
                        speedup_py=t_sim / t_py if t_py else None,
                        speedup_np=t_sim / t_np if t_np else None))
                    print(f"[{i}/{total}] {cls} n={n} s={s} "
                          f"t_sim={1e3 * t_sim:.3f}ms "
                          f"t_static_py={1e3 * t_py:.3f}ms "
                          f"t_static_np={1e3 * t_np:.3f}ms "
                          f"mismatches={mism}", flush=True)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
