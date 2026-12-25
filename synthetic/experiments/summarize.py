#!/usr/bin/env python3
"""Runner CSVs -> numbers behind Tables 7-11 / Figs. 4-6 and the
Sec. 6.3/6.5 additions, under results/summary/. Does not redraw
figures. Bootstrap: default_rng(0), B=2000."""

import argparse
import csv
import os
import statistics
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def read_rows(path):
    if not os.path.exists(path):
        print(f"skip (not found): {path}")
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def num(row, col):
    v = row.get(col)
    return None if v in (None, "", "None", "nan") else float(v)


def truthy(row, col):
    return str(row.get(col)) in ("True", "1", "true")


def group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def quantile(vals, q):
    vals = [v for v in vals if v is not None]
    return float(np.quantile(vals, q)) if vals else None


def summarize_scalability(rows, outdir):
    rows = [r for r in rows if r["cls"] != "GRID"]
    specs = [("table7_by_class.csv", "cls"), ("table8_by_degree.csv", "d"),
             ("table9_by_w.csv", "w")]
    fig = []
    for fname, key in specs:
        summary = []
        for (g, n), rs in sorted(group(rows, [key, "n_nominal"]).items(),
                                 key=lambda kv: (kv[0][0], int(kv[0][1]))):
            row = {key: g, "n_nominal": n, "runs": len(rs),
                   "median_time": median([num(r, "time") for r in rs]),
                   "timeout_rate": (sum(truthy(r, "timeout") for r in rs)
                                    / len(rs)),
                   "median_n": median([num(r, "n") for r in rs]),
                   "median_nvars": median([num(r, "nvars") for r in rs]),
                   "median_ncons": median([num(r, "ncons") for r in rs])}
            summary.append(row)
            fig.append(dict(panel=key, group=g, **{k: row[k] for k in
                            ("n_nominal", "runs", "median_time",
                             "timeout_rate")}))
        write_rows(os.path.join(outdir, fname), summary)
    write_rows(os.path.join(outdir, "figure4_data.csv"), fig)
    timeouts = [r for r in rows if truthy(r, "timeout")]
    print(f"scalability: {len(rows)} runs, {len(timeouts)} timeouts "
          f"({sum(r['cls'] == 'BA' for r in timeouts)} BA, "
          f"{sum(r['cls'] == 'ER' for r in timeouts)} ER)")


def summarize_mvcrs(rows, outdir):
    def agg(rs):
        return dict(runs=len(rs),
                    rho_median=median([num(r, "rho") for r in rs]),
                    rho_max=max(v for v in (num(r, "rho") for r in rs)
                                if v is not None),
                    k_dacs_median=median([num(r, "k_dacs") for r in rs]),
                    k_mvcrs_median=median([num(r, "k_mvcrs") for r in rs]))

    table = []
    le1 = [r for r in rows if num(r, "w") <= 1]
    if le1:
        table.append(dict(w="<=1", **agg(le1)))
    for (w,), rs in sorted(group([r for r in rows if num(r, "w") > 1],
                                  ["w"]).items(), key=lambda kv: float(kv[0][0])):
        table.append(dict(w=w, **agg(rs)))
    write_rows(os.path.join(outdir, "table10_rho.csv"), table)

    fig = []
    for (cls, w), rs in sorted(group(rows, ["cls", "w"]).items(),
                                key=lambda kv: (kv[0][0], float(kv[0][1]))):
        rhos = [num(r, "rho") for r in rs]
        fig.append(dict(cls=cls, w=w, runs=len(rs),
                        rho_median=median(rhos), rho_q1=quantile(rhos, .25),
                        rho_q3=quantile(rhos, .75)))
    for (w,), rs in sorted(group(rows, ["w"]).items(),
                            key=lambda kv: float(kv[0][0])):
        fig.append(dict(cls="ALL", w=w, runs=len(rs),
                        k_dacs_median=median([num(r, "k_dacs") for r in rs]),
                        k_mvcrs_median=median(
                            [num(r, "k_mvcrs") for r in rs])))
    write_rows(os.path.join(outdir, "figure5_data.csv"), fig)


def summarize_w_scan(rows, outdir):
    fig = []
    for (w,), rs in sorted(group(rows, ["w"]).items(),
                            key=lambda kv: float(kv[0][0])):
        fig.append(dict(
            w=w, runs=len(rs),
            nbr_optimal_rate=(sum(truthy(r, "nbr_is_opt") for r in rs)
                              / len(rs)),
            k_median=median([num(r, "k") for r in rs]),
            damage_median=median([num(r, "damage") for r in rs]),
            all_optimal=all(truthy(r, "optimal") for r in rs)))
    write_rows(os.path.join(outdir, "figure6_data.csv"), fig)
    le1 = [r for r in rows if num(r, "w") <= 1]
    gt1 = [r for r in rows if num(r, "w") > 1]
    print(f"w-scan: {len(rows)} runs; N(v0) optimal "
          f"{sum(truthy(r, 'nbr_is_opt') for r in le1)}/{len(le1)} at w<=1, "
          f"{sum(truthy(r, 'nbr_is_opt') for r in gt1)}/{len(gt1)} at w>1")


def summarize_heuristics(rows, outdir):
    table = []
    for method in ["H0", "H1", "H2", "H3", "H4", "H5"]:
        rs = [r for r in rows if r["method"] == method]
        if not rs:
            continue
        gaps = [num(r, "gap") for r in rs]
        table.append(dict(
            method=method, instances=len(rs),
            mean_gap=float(np.mean(gaps)), max_gap=max(gaps),
            optimal_rate=sum(abs(g) < 1e-9 for g in gaps) / len(gaps),
            median_k=median([num(r, "k") for r in rs]),
            median_damage=median([num(r, "damage") for r in rs]),
            median_cost=median([num(r, "cost") for r in rs]),
            median_time=median([num(r, "time") for r in rs])))
    write_rows(os.path.join(outdir, "table11_heuristics.csv"), table)

    # Paired H4 vs H5 over graphs (gap averaged over w per graph).
    per_graph = defaultdict(dict)
    for r in rows:
        if r["method"] in ("H4", "H5"):
            key = (r["cls"], r["n_nominal"], r["seed_index"])
            per_graph[key].setdefault(r["method"], []).append(num(r, "gap"))
    diffs = np.array([np.mean(v["H4"]) - np.mean(v["H5"])
                      for v in per_graph.values()
                      if "H4" in v and "H5" in v])
    if len(diffs):
        rng = np.random.default_rng(0)
        boot = [diffs[rng.integers(0, len(diffs), len(diffs))].mean()
                for _ in range(2000)]
        from scipy import stats

        nz = diffs[diffs != 0]
        p = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) \
            if len(nz) else 1.0
        write_rows(os.path.join(outdir, "heuristics_paired_h4_h5.csv"),
                   [dict(graphs=len(diffs),
                         mean_gap_diff_points=100 * float(diffs.mean()),
                         ci95_lo_points=100 * float(np.percentile(boot, 2.5)),
                         ci95_hi_points=100 * float(np.percentile(boot, 97.5)),
                         wilcoxon_p=p)])


def summarize_time_expanded(rows, outdir):
    summary = []
    for (cls, n, form), rs in sorted(
            group(rows, ["cls", "n_nominal", "formulation"]).items()):
        summary.append(dict(
            cls=cls, n_nominal=n, formulation=form, runs=len(rs),
            optimal=sum(truthy(r, "optimal") for r in rs),
            median_time=median([num(r, "total_time") for r in rs]),
            median_peak_rss_mb=median([num(r, "peak_rss_mb") for r in rs]),
            median_nvars=median([num(r, "nvars") for r in rs]),
            median_ncons=median([num(r, "ncons") for r in rs]),
            median_nnz=median([num(r, "nnz") for r in rs]),
            median_max_tm=median([num(r, "max_tm") for r in rs])))
    write_rows(os.path.join(outdir, "time_expanded_summary.csv"), summary)

    pairs = {}
    for r in rows:
        key = (r["cls"], r["n_nominal"], r["seed_index"], r["w"])
        pairs.setdefault(key, {})[r["formulation"]] = r
    paired = []
    both = [v for v in pairs.values() if len(v) == 2
            and all(truthy(r, "optimal") for r in v.values())]
    for cls in sorted({k[0] for k in pairs}):
        rs = [v for k, v in pairs.items()
              if k[0] == cls and v in both]
        if not rs:
            continue
        paired.append(dict(
            cls=cls, both_optimal=len(rs),
            max_cost_diff=max(abs(num(v["static"], "cost")
                                  - num(v["time-expanded"], "cost"))
                              for v in rs),
            median_time_ratio=median(
                [num(v["time-expanded"], "total_time")
                 / num(v["static"], "total_time") for v in rs]),
            median_rss_ratio=median(
                [num(v["time-expanded"], "peak_rss_mb")
                 / num(v["static"], "peak_rss_mb") for v in rs])))
    write_rows(os.path.join(outdir, "time_expanded_paired.csv"), paired)
    print(f"time-expanded: {len(pairs)} instances, "
          f"{len(both)} solved by both formulations")


def summarize_heuristics_large(rows, outdir):
    summary = []
    for (n,), rs in sorted(group(rows, ["n_nominal"]).items(),
                            key=lambda kv: int(kv[0][0])):
        row = dict(n_nominal=n, instances=len(rs),
                   mip_optimal=sum(truthy(r, "mip_optimal") for r in rs),
                   mip_median_time=median([num(r, "mip_time") for r in rs]),
                   mip_median_k=median([num(r, "mip_k") for r in rs]),
                   mip_median_damage=median(
                       [num(r, "mip_damage") for r in rs]),
                   mip_median_cost=median([num(r, "mip_cost") for r in rs]))
        for method in ["H1", "H2", "H3", "H4", "H5"]:
            gaps = []
            for r in rs:
                ref = (num(r, "mip_cost") if truthy(r, "mip_optimal")
                       else num(r, "mip_dual_bound"))
                if ref:
                    gaps.append(num(r, f"{method}_cost") / ref - 1)
            row[f"{method}_mean_gap"] = float(np.mean(gaps)) if gaps else None
            row[f"{method}_max_gap"] = max(gaps) if gaps else None
            # *_time is the total time (distance precomputation, and
            # for H5 the initial solution, included).
            row[f"{method}_median_time"] = median(
                [num(r, f"{method}_time") for r in rs])
            row[f"{method}_median_total_time"] = row[
                f"{method}_median_time"]
            if f"{method}_method_time" in rs[0]:
                row[f"{method}_median_method_time"] = median(
                    [num(r, f"{method}_method_time") for r in rs])
            row[f"{method}_median_k"] = median(
                [num(r, f"{method}_k") for r in rs])
            row[f"{method}_median_damage"] = median(
                [num(r, f"{method}_damage") for r in rs])
        summary.append(row)
    write_rows(os.path.join(outdir, "heuristics_large_summary.csv"), summary)


def summarize_ba(rows, outdir):
    summary = []
    for (d, w, cls), rs in sorted(group(rows, ["d", "w", "cls"]).items()):
        summary.append(dict(
            d=d, w=w, cls=cls, runs=len(rs),
            optimal=sum(truthy(r, "mip_optimal") for r in rs),
            median_time=median([num(r, "mip_time") for r in rs]),
            median_deg_v0=median([num(r, "deg_v0") for r in rs]),
            median_max_tm=median([num(r, "max_tm") for r in rs]),
            median_frac_tm_le2=median([num(r, "frac_tm_le2") for r in rs]),
            median_mean_ball_le=median([num(r, "mean_ball_le") for r in rs]),
            median_nnz=median([num(r, "nnz") for r in rs]),
            median_cost=median([num(r, "mip_cost") for r in rs]),
            median_k=median([num(r, "mip_k") for r in rs]),
            median_damage=median([num(r, "mip_damage") for r in rs]),
            median_lp_gap=median([num(r, "lp_gap") for r in rs]),
            median_node_count=median([num(r, "mip_node_count") for r in rs]),
            median_mip_gap=median([num(r, "mip_gap") for r in rs])))
    write_rows(os.path.join(outdir, "ba_diagnosis_summary.csv"), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir",
                        default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    outdir = os.path.join(args.results_dir, "summary")
    jobs = [("scalability.csv", summarize_scalability),
            ("mvcrs_comparison.csv", summarize_mvcrs),
            ("w_scan.csv", summarize_w_scan),
            ("heuristics.csv", summarize_heuristics),
            ("time_expanded_comparison.csv", summarize_time_expanded),
            ("heuristics_large.csv", summarize_heuristics_large),
            ("ba_diagnosis.csv", summarize_ba)]
    for fname, fn in jobs:
        rows = read_rows(os.path.join(args.results_dir, fname))
        if rows:
            fn(rows, outdir)


if __name__ == "__main__":
    main()
