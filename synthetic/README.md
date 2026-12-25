# Synthetic graphs (Secs. 6.1-6.5)

Generator, solvers, heuristics H0-H5, and the batch runners.
Sec. 6.6 (FIT IoT-LAB) is at the repository root.

- `dacs/generators.py` - RGG/ER/BA/WS, seed rules
- `dacs/evaluation.py` - simulator (Sec. 3.2), Lemma 2, Evaluator
- `dacs/solvers.py` - static MIP (Sec. 5), time-expanded MIP, MVCRS, brute force
- `dacs/heuristics.py` - H0-H5 (Sec. 6.5)
- `experiments/run_*.py` - one runner per experiment; conditions in
  `experiments/README.md`
- `experiments/summarize.py` - CSVs -> Tables 7-11, Figs. 4-6
- `examples/quickstart.py`, `tests/test_dacs.py`

## Install and run

Python 3.13, with NumPy, SciPy (`scipy.optimize.milp`, HiGHS) and
NetworkX. `requirements.txt` pins the versions used for the
Section 6.3/6.5 additions.

```
pip install -r requirements.txt
python3 examples/quickstart.py
python3 -m unittest discover -s tests -v
python3 experiments/run_mvcrs_comparison.py --smoke  # batch runner check
```

Runners append rows under `experiments/results/` and resume if
restarted. `--smoke` is a few small instances. Full runs can be long
(Sec. 6.3 hits the 600 s limit); see `experiments/README.md`.

Quickstart output (RGG, nominal |V| = 100, mean degree 6, `w = 3`, the
Section 6.5 seed rule with seed index 0):

```
RGG n=100 d=6 seed=31000: |V|=96 |E|=297 v0=6 deg(v0)=12 w=3
DACS  (static MIP): optimal=True defenders=2 damaged=11 cost=17 placement=[9, 20]
MVCRS (min cut)   : defenders=5 reached=14 cost=29 rho=1.706
heuristics (gap vs optimum):
  H0: defenders= 0 damaged= 96 cost=96 gap=464.7%
  H1: defenders=12 damaged= 1 cost=37 gap=117.6%
  H2: defenders= 2 damaged=11 cost=17 gap=0.0%
  H3: defenders= 4 damaged=25 cost=37 gap=117.6%
  H4: defenders= 2 damaged=11 cost=17 gap=0.0%
  H5: defenders= 2 damaged=11 cost=17 gap=0.0%
```

(|V| = 96 < 100 because only the largest connected component is kept.)

## Usage

```python
from dacs import (gen_graph, seed_for, source_maxdeg, solve_dacs_static,
                  solve_mvcrs, run_heuristics, simulate_damage)

G = gen_graph("RGG", n=100, d=6, seed=seed_for("6.5", n=100, s=0))
v0 = source_maxdeg(G)                 # maximum-degree vertex (Sec. 6.1)
opt = solve_dacs_static(G, v0, w=3.0) # Sec. 5 MIP, 600 s limit by default
print(opt["optimal"], opt["k"], opt["cost"], opt["placement"])
print(solve_mvcrs(G, v0, 3.0)["cost"])        # non-spreading defense
print(run_heuristics(G, v0, 3.0)["H5"])       # simulated annealing
print(len(simulate_damage(G, v0, opt["placement"])))  # re-evaluate (Sec. 6.1)
```

Solver dicts: `placement`, `k`, `cost` (incl. v0), `optimal`,
`mip_gap`, `dual_bound`, `time`. Vertices `0..n-1`.

## Setup notes (Sec. 6.1)

- Graph classes. RGG: `n` points uniform in the unit square, joined at
  distance `<= r = sqrt(d / (pi n))`. ER: edge probability `p = d / (n-1)`.
  BA: each new vertex attached with `m = floor(d / 2)` edges. WS: ring
  lattice with `k` = largest even integer `<= d`, rewiring probability 0.1.
  Graphs are generated with NetworkX. Only the largest connected
  component is kept, relabeled `0..N-1`. The code still has the
  parameter clamps from the original notebook (`p <= 1`, `m <= n-1`,
  `k >= 2`); they never take effect at the paper's parameters
  (nominal `n >= 50`, `d` in {4, 6, 8, 16}).
- Source. `v0` is a maximum-degree vertex; ties go to the smallest
  label (`source_maxdeg`). The Sec. 6.5 random-source check repeats
  the 1,080 Table 11 instances with one uniformly random source per
  graph, used for all three `w` values.
- Seed rules. `seed_for(experiment, n, s)` with seed index `s`
  (`n` = nominal number of vertices; `s = 0..29` in the main
  experiments, `s = 0..4` in the revision additions):

  | Experiment | Graph seed | Runner |
  |---|---|---|
  | Sec. 6.3 scalability (Tables 7–9, Fig. 4) | `1000 n + s` | `run_scalability.py` |
  | Sec. 6.4 DACS vs MVCRS (Table 10, Fig. 5) | `5000 + s` | `run_mvcrs_comparison.py` |
  | Sec. 6.4 w-scan (Fig. 6) | `9000 + s` | `run_w_scan.py` |
  | Sec. 6.5 heuristics (Table 11) | `31000 + s` | `run_heuristics.py` |
  | Sec. 6.3 addition: time-expanded comparison | `700000 + 1000 n + s` | `run_time_expanded_comparison.py` |
  | Sec. 6.5 addition: larger heuristics instances | `310000 + 1000 n + s` | `run_heuristics_large.py` |
  | Sec. 6.5 addition: random source (1,080 instances) | `31000 + s` (graphs); source `random.Random("rand|<class>|<n>|<s>")` | `run_random_source.py` |
  | Secs. 6.5/6.6 addition: H2/H3 k-cap | `310000 + 1000 n + s` (large; Sec. 6.6 testbed as in Sec. 6.6) | `run_kcap.py` |
  | Sec. 6.3 addition: BA diagnosis (d = 16, w = 10) | `910000 + s` | `run_ba_diagnosis.py` |
  | Sec. 6.3 addition: BA contrast (d = 8, w = 3) | `920000 + s` | `run_ba_diagnosis.py` |
  | Evaluation timing (not reported in the paper) | `20000 + 1000 n + s` | `run_evaluation_timing.py` |

  The Section 6.4/6.5, w-scan and BA-diagnosis rules do not include
  the graph class or `n`, so seed values repeat across classes and
  sizes. That is how the original notebook did it, and it is kept so
  the instances come out the same. Other random streams:

  - Sec. 6.2 validation draws each instance (class, nominal size, mean
    degree, graph seed, source, placement/`w`) from a single
    `random.Random` stream per check, seeded 1001 (simulator vs
    Lemma 2), 1002 (MIP vs exhaustive search) and 1003 (MIP vs
    simulator re-evaluation); see `run_validation.py`.
  - Sec. 6.5 H5 (both evaluations): `random.Random(0)` for every
    instance; H3 betweenness source sampling with at most 200 sources
    (inactive at `n <= 200`): seed 0. H2 degree ties are broken by
    increasing distance from the source in both evaluations.
  - The paired H4–H5 bootstrap confidence interval in Sec. 6.5:
    NumPy `default_rng(0)`, 2,000 resamples (in `summarize.py`).
  - Evaluation timing placements:
    `random.Random("B2|<class>|<n>|<s>")` with the class lower-case.
  - Secs. 6.5/6.6 H2/H3 k-cap (`run_kcap.py`): cap relaxation (all
    candidates) and candidate restriction to `1 <= T_M <= 2`
    (also `<= 3`), with/without the paper cap `k <= 3 deg(v0) + 5`.
    Large instances reuse the larger-heuristics set (180); testbed
    instances are the Sec. 6.6 heuristics set (180). Reference costs
    are not recomputed; H3 betweenness sampling seed 0.
- Solver and limits. Exact solutions use SciPy `milp` (HiGHS 1.8.0 in
  the Section 6.1 environment; Python 3.13.18 / SciPy 1.16.3 for the
  later additions). `solve_dacs_static` defaults to the 600 s limit
  of Section 6.1. The comparison runs used 60 s, which is the default
  in `solve_dacs_time_expanded`. The `optimal` flag is set only when
  optimality was proved within the limit; otherwise the best incumbent
  found, the MIP gap and the dual bound are returned. One detail
  matters for timing: the original runs passed only the time limit to
  SciPy `milp`, so `mip_rel_gap` stayed at its default `1e-4`
  (Sec. 6.1). The batch runners do the same, through
  `experiments/mip_models.py`, which also keeps the original variable
  encoding. Model sizes, node counts and times from the runners are
  therefore the ones from the reported runs. `dacs/solvers.py` passes
  `mip_rel_gap = 0` instead. The optima are the same; the times need
  not be.
- Cost evaluation. Costs in the paper were re-evaluated with the
  simulator after solving. `simulate_damage` is that simulator;
  `damage_static` and `Evaluator` give the same damage set (Lemma 2).

## Solvers, heuristics

- `solve_dacs_static`: Sec. 5 MIP, coefficients in {-1, 0, 1}, no
  big-M, constraints for `v` from the ball of radius `T_M(v)`.
- `solve_dacs_time_expanded`: Sec. 6.3 comparison form, `t = 0..T`.
- MVCRS: `solve_mvcrs` (min cut, Sec. 6.6 form), `solve_mvcrs_mip`
  (Sec. 6.4). Same optimum.
- `run_heuristics`: conditions in `dacs/heuristics.py` docstring.
  Unused options (`h2_tie="label"`, `annealing_rng="numpy"`) are
  leftovers.
- Heuristic times are total times, same environment as the MIP
  (Sec. 6.1: Xeon 2.20 GHz, Python 3.13.18, SciPy 1.16.3):
  precomputation + method, H5 also initial solution. Larger-scale
  medians at |V| = 2000: H3 1.96 s, H4 2.53 s, H5 3.06 s, MIP 23.3 s.

## Not included

Raw per-instance outputs (runners write new CSVs). Also left out,
not reported in the paper: grid class, set-cover instances, H3b,
real-network heuristic comparison.

MIT, see `LICENSE` (same text as the root `LICENSE`; duplicated so
this directory can be taken out on its own). Cite the paper;
`CITATION.cff` is in the repository root.
