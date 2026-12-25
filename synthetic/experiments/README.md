# Batch runners (Secs. 6.2-6.6)

- `run_validation.py` - Sec. 6.2. A1 10,000 / A2 1,000 / A3 300.
  -> `validation.csv`
- `run_scalability.py` - Sec. 6.3, Tables 7-9, Fig. 4. 4 classes x
  n in {50,...,2000} x d in {4,8,16} x w in {0.5,1.5,3,10} x 30 seeds
  = 8,640; 600 s. -> `scalability.csv`
- `run_mvcrs_comparison.py` - Sec. 6.4, Table 10, Fig. 5. 4 classes x
  n in {60,100} x d=6 x 9 w x 30 seeds = 2,160; 600 s.
  -> `mvcrs_comparison.csv`
- `run_w_scan.py` - Sec. 6.4, Fig. 6. 4 classes x n=100 x d=6 x 42 w
  x 30 seeds = 5,040; 600 s. -> `w_scan.csv`
- `run_heuristics.py` - Sec. 6.5, Table 11. 4 classes x n in
  {60,100,200} x d=6 x w in {1.5,3,10} x 30 seeds = 1,080; MIP 600 s.
  -> `heuristics.csv`
- `run_time_expanded_comparison.py` - Sec. 6.3 addition.
  -> `time_expanded_comparison.csv`
- `run_heuristics_large.py` - Sec. 6.5 addition.
  -> `heuristics_large.csv`
- `run_random_source.py` - Sec. 6.5 addition. The 1,080 Table 11
  instances with a uniformly random source (one per graph, same for
  `w` in {1.5, 3, 10}); graph seeds `31000 + s`, source from
  `random.Random("rand|<class>|<n>|<s>")`. Writes
  `random_source_results.csv` in the working directory.
- `run_kcap.py` - Secs. 6.5/6.6 addition. H2/H3 k-cap sensitivity:
  cap relaxation (all candidates) and candidate restriction to
  `1 <= T_M <= 2` (also `<= 3`), with/without the paper cap
  `k <= 3 deg(v0) + 5`. Large: larger-heuristics set (180);
  testbed: Sec. 6.6 heuristics set (180); reference costs not
  recomputed. For the synthetic (large) instances, run
  `run_heuristics_large.py` first. -> `kcap_results.csv`
- `run_ba_diagnosis.py` - Sec. 6.3 addition. -> `ba_diagnosis.csv`
- `run_evaluation_timing.py` - not reported. -> `evaluation_timing.csv`
- `summarize.py` - Tables 7-11, Figs. 4-6, into `results/summary/`
- `check_environment.py` - Sec. 6.1 environment

Conditions for the additions are in their docstrings.
Seeds: Sec. 6.3 `1000n + s`, Sec. 6.4 `5000 + s`, w-scan `9000 + s`,
Sec. 6.5 `31000 + s`, time-expanded `700000 + 1000n + s`, larger
heuristics `310000 + 1000n + s`, random source `31000 + s` (graphs), k-cap (large)
`310000 + 1000n + s`,
BA `910000 + s` / `920000 + s`,
evaluation timing `20000 + 1000n + s`. Full table in `../README.md`.
6.4/6.5/w-scan seeds omit class and n, as in the original runs.

## Running

```
pip install -r ../requirements.txt
python3 check_environment.py
python3 run_mvcrs_comparison.py --smoke   # seconds; not paper data
python3 run_mvcrs_comparison.py           # full run
python3 summarize.py
```

Output `results/<name>.csv` (`--out`; `--smoke` writes
`results/smoke_<name>.csv`). Rows appended as computed; rerunning
resumes. Delete the CSV to redo. Rows include defender count and
damage (simulator), not just cost.

`--time-limit`: defaults are the paper's (600 s main, 60 s additions).
Changing it changes timeout counts.

Scalability alone had 177 solves at the 600 s limit; full rerun is
days. No parallelization (time/memory are reported); run one at a
time on an idle machine if comparing times.

## Notes

- `mip_models.py` keeps the model encoding and solver options of the
  original runs: only the time limit is passed to SciPy `milp`, and
  `mip_rel_gap` is left at its default. The solvers in
  `../dacs/solvers.py` give the same optima with a slightly different
  encoding and `mip_rel_gap = 0`, so their times and node counts are
  not the paper's. See the module docstring.
- The heuristic implementation conditions are the same in the original
  §6.5 evaluation and the larger-scale addition (H2 ties by distance from
  the source, H3 betweenness capped at 200 sampled sources with seed 0,
  H5 by `random.Random(0)` for every instance); both runners select them
  explicitly (see `../dacs/heuristics.py`).
- Heuristic running times are total times, measured in the same
  environment as the MIP (§6.1: Intel Xeon 2.20 GHz, Python 3.13.18,
  SciPy 1.16.3), so they are directly comparable with the MIP times.
  `{method}_total_time` (also `{method}_time`, the column aggregated by
  `summarize.py`) is the distance precomputation (`precomp_time`) plus
  the method time (`{method}_method_time`); for H5 it also
  includes computing the initial solution (H0/H1/H2/H4, summed in
  `H5_init_time`) before the annealing part (`H5_method_time`).
  Median total times in the larger-scale evaluation were,
  at |V| = 500 / 1000 / 2000, 0.34 / 0.74 / 1.96 s for H3,
  0.12 / 0.51 / 2.53 s for H4 and 0.39 / 0.86 / 3.06 s for H5, against
  median MIP times of 1.4 / 5.4 / 23.3 s.
- Not included (unreported): set-cover instances, H3b, real-network
  comparison, A4. Grid is behind `--include-grid`.
- `summarize.py` does not redraw figures.
- Times/timeouts/memory depend on hardware and solver version;
  instances, optima, costs, defender counts, damage do not (up to
  the `mip_rel_gap` note in Sec. 6.1).
