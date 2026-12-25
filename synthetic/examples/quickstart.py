#!/usr/bin/env python3
"""One Sec. 6.5 instance. Run from synthetic/: python3 examples/quickstart.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from dacs import (gen_graph, run_heuristics, seed_for, simulate_damage,
                  solve_dacs_static, solve_mvcrs, source_maxdeg)


def main():
    # Sec. 6.5 setting: RGG, nominal |V| = 100, mean degree 6, seed index 0.
    seed = seed_for("6.5", n=100, s=0)
    G = gen_graph("RGG", n=100, d=6, seed=seed)
    v0 = source_maxdeg(G)
    w = 3.0
    print(f"RGG n=100 d=6 seed={seed}: |V|={G.number_of_nodes()} "
          f"|E|={G.number_of_edges()} v0={v0} deg(v0)={G.degree(v0)} w={w:g}")

    opt = solve_dacs_static(G, v0, w)
    dmg = simulate_damage(G, v0, opt["placement"])
    print(f"DACS  (static MIP): optimal={opt['optimal']} "
          f"defenders={opt['k']} damaged={len(dmg)} cost={opt['cost']:g} "
          f"placement={opt['placement']}")
    assert opt["optimal"]
    assert abs(w * opt["k"] + len(dmg) - opt["cost"]) < 1e-9

    mvcrs = solve_mvcrs(G, v0, w)
    print(f"MVCRS (min cut)   : defenders={mvcrs['k']} "
          f"reached={len(mvcrs['reached'])} cost={mvcrs['cost']:g} "
          f"rho={mvcrs['cost'] / opt['cost']:.3f}")

    print("heuristics (gap vs optimum):")
    for name, r in run_heuristics(G, v0, w).items():
        print(f"  {name}: defenders={r['k']:2d} damaged={r['damage']:3d} "
              f"cost={r['cost']:g} gap={r['cost'] / opt['cost'] - 1:.1%}")


if __name__ == "__main__":
    main()
