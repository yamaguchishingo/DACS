"""Shared runner plumbing. Rows are appended to the CSV as computed;
rows already present are skipped, so rerunning resumes. --smoke uses
a few small instances and writes a separate file (not paper data)."""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_ROOT = os.path.dirname(HERE)
if SYNTHETIC_ROOT not in sys.path:
    sys.path.insert(0, SYNTHETIC_ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import networkx as nx  # noqa: E402

from dacs import gen_graph, seed_for, simulate_damage, source_maxdeg  # noqa: E402

CLASSES = ["RGG", "ER", "BA", "WS"]


def make_instance(cls, n, d, seed):
    """Generate one graph and its maximum-degree source (Sec. 6.1).

    ``GRID`` is not part of the manuscript; it is the deterministic
    square grid that the original scalability notebook ran alongside the
    four random classes (mean degree fixed at 4, seed unused).  It is
    only generated when a runner is called with ``--include-grid``.
    """
    cls = str(cls).upper()
    if cls == "GRID":
        import math

        s = max(2, int(round(math.sqrt(n))))
        G = nx.grid_2d_graph(s, s)
        lcc = max(nx.connected_components(G), key=len)
        G = nx.convert_node_labels_to_integers(G.subgraph(lcc))
        H = nx.Graph()
        H.add_nodes_from(range(G.number_of_nodes()))
        H.add_edges_from(G.edges())
        G = H
    else:
        G = gen_graph(cls, n, d, seed)
    return G, source_maxdeg(G)


def placement_str(placement):
    return "" if placement is None else ";".join(str(v) for v in placement)


def simulator_cost(G, v0, placement, w):
    """``(cost, damage)`` of a placement, evaluated by the simulator.

    All costs reported in the manuscript were re-evaluated this way
    (Sec. 6.1).  Returns ``(None, None)`` if there is no placement.
    """
    if placement is None:
        return None, None
    damage = len(simulate_damage(G, v0, placement))
    return w * len(set(placement) - {v0}) + damage, damage


class CsvResume:
    """Append-only CSV; done(key) if that row is already in the file."""

    def __init__(self, path, fieldnames, key_fields):
        self.path = path
        self.fieldnames = list(fieldnames)
        self.key_fields = list(key_fields)
        self._done = set()
        self.rows = []
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    self.rows.append(row)
                    self._done.add(self._key(row))
            missing = [c for c in self.fieldnames
                       if self.rows and c not in self.rows[0]]
            if missing:
                raise ValueError(
                    f"{path} exists but lacks columns {missing}; "
                    "move it aside before rerunning with this version")
            print(f"resuming {path}: {len(self.rows)} rows present",
                  flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fh = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames,
                                       extrasaction="ignore")
        if os.path.getsize(path) == 0:
            self._writer.writeheader()
            self._fh.flush()

    def _key(self, row):
        return tuple(str(row.get(c, "")) for c in self.key_fields)

    def done(self, key_row):
        return self._key(key_row) in self._done

    def add(self, row):
        self._writer.writerow({c: row.get(c) for c in self.fieldnames})
        self._fh.flush()
        self.rows.append(row)
        self._done.add(self._key(row))

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def add_common_args(parser, default_out, default_time_limit=None):
    parser.add_argument(
        "--out", default=None,
        help=f"output CSV (default: results/{default_out}; "
             "with --smoke, results/smoke_<name>)")
    parser.add_argument(
        "--smoke", action="store_true",
        help="run a tiny subset (seconds) to check the runner; "
             "the output is not paper data")
    if default_time_limit is not None:
        parser.add_argument(
            "--time-limit", type=float, default=default_time_limit,
            help=f"per-solve MIP time limit in seconds "
                 f"(default: {default_time_limit:g}, as in the paper)")
    return parser


def resolve_out(args, default_out):
    if args.out:
        return args.out
    name = ("smoke_" + default_out) if args.smoke else default_out
    return os.path.join(HERE, "results", name)


def parse_args(parser, default_out, default_time_limit=None):
    add_common_args(parser, default_out, default_time_limit)
    args = parser.parse_args()
    args.out = resolve_out(args, default_out)
    return args


__all__ = [
    "CLASSES", "CsvResume", "gen_graph", "make_instance", "parse_args",
    "placement_str", "seed_for", "simulator_cost", "source_maxdeg",
]
