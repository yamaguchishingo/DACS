#!/usr/bin/env python3
"""Run from synthetic/: python3 -m unittest discover -s tests -v"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import networkx as nx

from dacs import (Evaluator, brute_force_dacs, brute_force_mvcrs,
                  damage_static, gen_graph, run_heuristics, seed_for,
                  simulate_damage, solve_dacs_static,
                  solve_dacs_time_expanded, solve_mvcrs, solve_mvcrs_mip,
                  source_maxdeg)


class TestGenerators(unittest.TestCase):
    def test_deterministic_connected_relabeled(self):
        for cls in ("RGG", "ER", "BA", "WS"):
            G1 = gen_graph(cls, 60, 6, seed=12345)
            G2 = gen_graph(cls, 60, 6, seed=12345)
            self.assertEqual(sorted(G1.edges()), sorted(G2.edges()), cls)
            self.assertEqual(set(G1.nodes), set(range(G1.number_of_nodes())))
            self.assertTrue(nx.is_connected(G1), cls)
            self.assertTrue(all(u != v for u, v in G1.edges()), cls)

    def test_seed_rules(self):
        self.assertEqual(seed_for("6.3", 500, 7), 500007)
        self.assertEqual(seed_for("6.4", 100, 7), 5007)
        self.assertEqual(seed_for("6.5", 200, 7), 31007)
        self.assertEqual(seed_for("w-scan", 100, 7), 9007)
        self.assertEqual(seed_for("revision-time-expanded", 500, 3), 1200003)
        self.assertEqual(seed_for("revision-heuristics-large", 500, 3), 810003)

    def test_source_is_max_degree_smallest_label(self):
        G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3)])
        self.assertEqual(source_maxdeg(G), 1)  # deg 3, unique maximum
        G = nx.cycle_graph(5)
        self.assertEqual(source_maxdeg(G), 0)  # tie -> smallest label


class TestEvaluation(unittest.TestCase):
    def test_tie_blocking_example(self):
        # Manuscript Sec. 3.3 worked example: path v0-x-u plus edge y-x,
        # W0 = {y}.  x is reached simultaneously (damaged, disinfected),
        # u is protected although d(v0, u) = d(W0, u) = 2.
        G = nx.Graph()
        G.add_nodes_from(range(4))          # 0=v0, 1=x, 2=u, 3=y
        G.add_edges_from([(0, 1), (1, 2), (3, 1)])
        self.assertEqual(simulate_damage(G, 0, {3}), {0, 1})
        self.assertEqual(damage_static(G, 0, {3}), {0, 1})
        self.assertEqual(Evaluator(G, 0).damage({3}), {0, 1})

    def test_three_evaluations_agree(self):
        rng = random.Random(20261222)
        for trial in range(60):
            cls = rng.choice(["RGG", "ER", "BA", "WS"])
            G = gen_graph(cls, rng.randint(8, 40), rng.choice([4, 6, 8]),
                          seed=rng.randrange(10 ** 6))
            v0 = rng.randrange(G.number_of_nodes())
            ev = Evaluator(G, v0)
            cand = [u for u in G if u != v0]
            W0 = set(rng.sample(cand, rng.randint(0, len(cand) // 2)))
            expected = simulate_damage(G, v0, W0)
            self.assertEqual(damage_static(G, v0, W0), expected)
            self.assertEqual(ev.damage(W0), expected)

    def test_unreachable_vertices_never_damaged(self):
        G = nx.Graph()
        G.add_nodes_from(range(6))
        G.add_edges_from([(0, 1), (1, 2), (3, 4), (4, 5)])
        self.assertEqual(simulate_damage(G, 0, []), {0, 1, 2})
        self.assertEqual(damage_static(G, 0, []), {0, 1, 2})
        self.assertEqual(Evaluator(G, 0).damage([]), {0, 1, 2})


class TestSolversAgainstBruteForce(unittest.TestCase):
    def test_small_instances_all_classes(self):
        for cls in ("RGG", "ER", "BA", "WS"):
            for s in range(3):
                G = gen_graph(cls, 12, 4, seed=1000 + s)
                v0 = source_maxdeg(G)
                for w in (0.5, 1.5, 3.0, 10.0):
                    opt_cost, _ = brute_force_dacs(G, v0, w)
                    static = solve_dacs_static(G, v0, w)
                    self.assertTrue(static["optimal"], (cls, s, w))
                    self.assertAlmostEqual(static["cost"], opt_cost)
                    # Placement re-evaluated by the simulator (Sec. 6.1).
                    dmg = simulate_damage(G, v0, static["placement"])
                    self.assertAlmostEqual(
                        w * static["k"] + len(dmg), opt_cost)
                    timeexp = solve_dacs_time_expanded(G, v0, w)
                    self.assertTrue(timeexp["optimal"], (cls, s, w))
                    self.assertAlmostEqual(timeexp["cost"], opt_cost)
                    mvcrs_cost, _ = brute_force_mvcrs(G, v0, w)
                    self.assertAlmostEqual(
                        solve_mvcrs(G, v0, w)["cost"], mvcrs_cost)
                    self.assertAlmostEqual(
                        solve_mvcrs_mip(G, v0, w)["cost"], mvcrs_cost)
                    # Proposition 4(a): DACS <= MVCRS; equality at w = 1
                    # is checked separately below.
                    self.assertLessEqual(opt_cost, mvcrs_cost + 1e-9)

    def test_rho_equals_one_at_w1(self):
        for cls in ("RGG", "ER", "BA", "WS"):
            G = gen_graph(cls, 40, 6, seed=777)
            v0 = source_maxdeg(G)
            dacs = solve_dacs_static(G, v0, 1.0)
            mvcrs = solve_mvcrs(G, v0, 1.0)
            self.assertAlmostEqual(dacs["cost"], mvcrs["cost"])
            # Theorem 1: optimum is 1 + w * deg(v0) for w <= 1.
            self.assertAlmostEqual(dacs["cost"], 1 + G.degree(v0))

    def test_disconnected_graph(self):
        G = nx.Graph()
        G.add_nodes_from(range(7))
        G.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6)])
        opt_cost, _ = brute_force_dacs(G, 0, 3.0)
        self.assertAlmostEqual(solve_dacs_static(G, 0, 3.0)["cost"], opt_cost)
        self.assertAlmostEqual(
            solve_dacs_time_expanded(G, 0, 3.0)["cost"], opt_cost)


class TestHeuristics(unittest.TestCase):
    def test_costs_not_below_optimum_and_h5_not_worse_than_init(self):
        for cls in ("RGG", "BA"):
            G = gen_graph(cls, 60, 6, seed=seed_for("6.5", 60, 0))
            v0 = source_maxdeg(G)
            w = 3.0
            opt = solve_dacs_static(G, v0, w)
            self.assertTrue(opt["optimal"])
            for kwargs in (dict(),
                           dict(h2_tie="label", annealing_rng="numpy",
                                annealing_seed=31017)):
                res = run_heuristics(G, v0, w, **kwargs)
                for name, r in res.items():
                    self.assertGreaterEqual(r["cost"] + 1e-9, opt["cost"],
                                            (cls, name))
                    dmg = simulate_damage(G, v0, r["placement"])
                    self.assertEqual(r["damage"], len(dmg), (cls, name))
                    self.assertAlmostEqual(r["cost"], w * r["k"] + len(dmg))
                init_cost = min(res[m]["cost"] for m in ("H0", "H1", "H2", "H4"))
                self.assertLessEqual(res["H5"]["cost"], init_cost + 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
