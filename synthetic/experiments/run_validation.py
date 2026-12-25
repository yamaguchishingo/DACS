#!/usr/bin/env python3
"""Sec. 6.2. A1: simulator vs Lemma 2, 10,000 instances,
random.Random(1001). A2: MIP vs exhaustive search, 1,000,
Random(1002). A3: MIP vs simulator re-evaluation, 300, Random(1003).
Source is uniform here, not maximum-degree. A4 is not included."""

import argparse
import random

from common import CsvResume, gen_graph, parse_args
from dacs import brute_force_dacs, damage_static, simulate_damage
from dacs.evaluation import Evaluator
from mip_models import solve_model

FIELDS = ["check", "instances", "compared", "mismatches"]


def random_instance(rng, nmin, nmax):
    while True:
        cls = rng.choice(["RGG", "ER", "BA", "WS"])
        G = gen_graph(cls, rng.randint(nmin, nmax),
                      rng.choice([3, 4, 6, 8]), seed=rng.randrange(10 ** 9))
        if G.number_of_nodes() >= 4:
            return G, rng.choice(list(G.nodes)), cls


def check_a1(trials):
    rng = random.Random(1001)
    mm_fast = mm_static = 0
    for _ in range(trials):
        G, v0, _ = random_instance(rng, 6, 200)
        cand = [v for v in G if v != v0]
        k = (rng.randint(0, len(cand)) if rng.random() < 0.3
             else rng.randint(0, max(1, len(cand) // 3)))
        W = set(rng.sample(cand, k))
        sim = simulate_damage(G, v0, W)
        mm_fast += sim != Evaluator(G, v0).damage(W)
        mm_static += sim != damage_static(G, v0, W)
    return [dict(check="A1 simulator vs static (numpy evaluator)",
                 instances=trials, compared=trials, mismatches=mm_fast),
            dict(check="A1 simulator vs static (python BFS)",
                 instances=trials, compared=trials, mismatches=mm_static)]


def check_a2(trials, time_limit):
    rng = random.Random(1002)
    bad_obj = bad_sim = 0
    for _ in range(trials):
        G, v0, _ = random_instance(rng, 4, 12)
        w = rng.choice([0.5, 1, 1.5, 2, 3, 4.5, 10])
        opt_bf, _ = brute_force_dacs(G, v0, w)
        r = solve_model(G, v0, w, "static", time_limit)
        bad_obj += r["cost"] is None or abs(r["cost"] - opt_bf) > 1e-6
        sim_cost = (None if r["placement"] is None else
                    w * len(r["placement"])
                    + len(simulate_damage(G, v0, r["placement"])))
        bad_sim += sim_cost is None or abs(sim_cost - opt_bf) > 1e-6
    return [dict(check="A2 MIP objective vs brute force",
                 instances=trials, compared=trials, mismatches=bad_obj),
            dict(check="A2 MIP placement re-evaluated by simulator "
                       "vs brute force",
                 instances=trials, compared=trials, mismatches=bad_sim)]


def check_a3(trials, time_limit):
    rng = random.Random(1003)
    bad = compared = 0
    for _ in range(trials):
        G, v0, _ = random_instance(rng, 20, 200)
        w = rng.choice([0.5, 1.5, 3, 10])
        r = solve_model(G, v0, w, "static", time_limit)
        if not r["optimal"]:
            continue
        compared += 1
        sim_cost = (w * len(r["placement"])
                    + len(simulate_damage(G, v0, r["placement"])))
        bad += abs(sim_cost - r["cost"]) > 1e-6
    return [dict(check="A3 MIP objective vs simulator re-evaluation "
                       "(nominal n up to 200)",
                 instances=trials, compared=compared, mismatches=bad)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parse_args(parser, "validation.csv", default_time_limit=600.0)
    counts = (30, 20, 10) if args.smoke else (10000, 1000, 300)
    rows = (check_a1(counts[0]) + check_a2(counts[1], args.time_limit)
            + check_a3(counts[2], args.time_limit))
    with CsvResume(args.out, FIELDS, ["check"]) as out:
        for row in rows:
            print(row, flush=True)
            if not out.done(row):
                out.add(row)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
