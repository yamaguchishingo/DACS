#!/usr/bin/env python3
"""Versions and one small milp solve. HiGHS comes with SciPy, so the
SciPy version identifies it (main runs: HiGHS 1.8.0, Sec. 6.1;
additions: Python 3.13.18 / SciPy 1.16.3 / NetworkX 3.7 / NumPy 2.4.6)."""

import argparse
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None,
                        help="also write the report to this file")
    args = parser.parse_args()

    import networkx
    import numpy
    import scipy

    lines = [
        f"python {platform.python_version()} ({sys.executable})",
        f"scipy {scipy.__version__} (bundled HiGHS via scipy.optimize.milp)",
        f"numpy {numpy.__version__}",
        f"networkx {networkx.__version__}",
        f"platform {platform.platform()}",
        f"processor {platform.processor() or 'unknown'}",
    ]
    # Solve one tiny instance, to check that milp runs.
    from common import make_instance
    from mip_models import solve_model

    G, v0 = make_instance("RGG", 60, 6, 31000)
    r = solve_model(G, v0, 3.0, "static", 60.0)
    lines.append(f"milp sanity: RGG n=60 seed=31000 w=3 cost={r['cost']} "
                 f"k={r['k']} optimal={r['optimal']}")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)


if __name__ == "__main__":
    main()
