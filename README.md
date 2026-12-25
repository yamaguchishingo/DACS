# DACS

DACS (Damage-Aware Competitive Seeding) places spreading defenders in
a network to suppress a botnet. The defenders spread from their
initial positions at the same speed as the malware; a vertex reached
by a defender first is protected, and one reached at the same time is
damaged but does not pass the infection on. The cost is $w$ per
defender plus the number of damaged vertices. This repository has
the exact solver, the heuristics, and the experiments in the paper.

Code and results for "Damage-Aware Competitive Seeding: Complexity and
Exact Optimization of Spreading Defenders for IoT Botnet Suppression"
(Shingo Yamaguchi, 2026).

- Section 6.6 (FIT IoT-LAB, Grenoble and Lille):
  `iotlab_dacs_evaluation.ipynb`, with results in `results/` and
  figures in `figures/`
- Sections 6.1-6.5 (synthetic graphs): `synthetic/experiments/`
  (`run_*.py` scripts, including `run_random_source.py` for the
  random-source evaluation in Section 6.5). Details in
  `synthetic/README.md` and `synthetic/experiments/README.md`.

Sec. 6.6 files:

- `iotlab_dacs_evaluation.ipynb`
- `results/iotlab_nodes.json` - node list from the FIT IoT-LAB API,
  2026-12-14, SHA-256
  `756bab65df1acadd1406f8df01e06871fc65f12c7536b36e12003cc96c5b97cf`
  (see `DATA_NOTICE.md`)
- `results/full/` - CSVs from the reported run; `main.csv` is one row
  per infection source and weight, `table_*.csv` are the aggregated
  tables as printed in the paper (kept so the printed numbers can be
  checked without rerunning the aggregation)
- `figures/`

## Sec. 6.6 notebook

Install `requirements.txt` (Python 3.13; versions in
`results/full/run_info.json`) or use Colab. Keep
`results/iotlab_nodes.json` in place, otherwise the notebook fetches
the current node list and the numbers change. `MODE = "full"`, run
all cells; a few hours. Cached results in `results/full/` are reused;
delete the CSVs to redo.

Edges are by distance (3D Euclidean <= r), not measured radio links.
All DACS instances solved to proven optimality (gap 0), 600 s limit.

## Synthetic experiments

```
cd synthetic
pip install -r requirements.txt
python3 examples/quickstart.py
python3 -m unittest discover -s tests -v
python3 experiments/run_mvcrs_comparison.py --smoke
python3 experiments/run_mvcrs_comparison.py           # 2,160 instances
python3 experiments/summarize.py
```

Runners default to the paper's conditions, append rows to a CSV under
`synthetic/experiments/results/`, and resume if restarted. Full runs
can be long (Sec. 6.3 has 600 s timeouts); see
`synthetic/experiments/README.md`. Instances/optima/defender counts/
damage are machine-independent; times, timeout counts and peak
memory are not.

## License, citation

Code MIT (`LICENSE`; `synthetic/LICENSE` is the same text, duplicated
so `synthetic/` can be taken out on its own). Results CC BY 4.0.
Node snapshot is third-party data, see `DATA_NOTICE.md`.

`CITATION.cff` for citation. IoT-LAB data: cite Adjih et al. (2015).
