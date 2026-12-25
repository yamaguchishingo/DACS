"""Graph generation as in Sec. 6.1. Only the largest connected
component is kept, relabeled 0..N-1, so N can be below the nominal n.
The clamps (p <= 1, m <= n-1, k >= 2) are from the original notebook;
inactive at the paper's parameters (n >= 50, d in {4, 6, 8, 16})."""

import math

import networkx as nx

GRAPH_CLASSES = ("RGG", "ER", "BA", "WS")

# Seed rules; s = seed index, n = nominal size. 6.4/6.5 rules omit
# class and n (seed reused across them, as in the notebook; kept so
# the instances match).
_SEED_RULES = {
    # Manuscript experiments (Sec. 6.1 gives these three as examples).
    "6.3": lambda n, s: 1000 * n + s,        # scalability
    "6.4": lambda n, s: 5000 + s,            # DACS vs MVCRS
    "6.5": lambda n, s: 31000 + s,           # heuristics
    # Further manuscript experiments, not spelled out in Sec. 6.1.
    "w-scan": lambda n, s: 9000 + s,         # Sec. 6.4, w scan (n = 100)
    "eval-timing": lambda n, s: 20000 + 1000 * n + s,
    # Revision experiments (Secs. 6.3 and 6.5 additions).
    "revision-time-expanded": lambda n, s: 700000 + 1000 * n + s,
    "revision-heuristics-large": lambda n, s: 310000 + 1000 * n + s,
    "revision-ba-diagnosis": lambda n, s: 910000 + s,   # n=1000, d=16, w=10
    "revision-ba-contrast": lambda n, s: 920000 + s,    # n=1000, d=8, w=3
}


def seed_for(experiment, n, s):
    """Graph seed for experiment; rules in _SEED_RULES / README."""
    try:
        rule = _SEED_RULES[experiment]
    except KeyError:
        raise ValueError(
            f"unknown experiment {experiment!r}; "
            f"choose from {sorted(_SEED_RULES)}"
        ) from None
    return rule(int(n), int(s))


def gen_graph(cls, n, d, seed):
    """Sec. 6.1 graph; largest component, relabeled 0..N-1."""
    cls = str(cls).upper()
    n = int(n)
    if cls == "RGG":
        r = math.sqrt(d / (math.pi * n))
        G = nx.random_geometric_graph(n, r, seed=seed)
    elif cls == "ER":
        G = nx.gnp_random_graph(n, min(1.0, d / max(1, n - 1)), seed=seed)
    elif cls == "BA":
        m = max(1, min(int(d // 2), n - 1))
        G = nx.barabasi_albert_graph(n, m, seed=seed)
    elif cls == "WS":
        k = max(2, min(int(d) - int(d) % 2, 2 * ((n - 1) // 2)))
        G = nx.watts_strogatz_graph(n, k, 0.1, seed=seed)
    else:
        raise ValueError(f"unknown graph class {cls!r}; choose from {GRAPH_CLASSES}")
    lcc = max(nx.connected_components(G), key=len)
    G = nx.convert_node_labels_to_integers(G.subgraph(lcc))
    H = nx.Graph()
    H.add_nodes_from(range(G.number_of_nodes()))
    H.add_edges_from((a, b) for a, b in G.edges() if a != b)
    return H


# Name used in the original experiment notebook.
make_graph = gen_graph


def source_maxdeg(G):
    """Maximum-degree vertex (smallest label on ties), the Sec. 6.1 source."""
    return max(G.nodes, key=lambda v: (G.degree(v), -v))


pick_v0 = source_maxdeg
