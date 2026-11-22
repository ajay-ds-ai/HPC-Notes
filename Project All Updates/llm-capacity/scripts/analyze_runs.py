#!/usr/bin/env python3
"""Aggregate every finished run under results/runs into report tables and figures.

    python scripts/analyze_runs.py            # all experiments found
    python scripts/analyze_runs.py --only E3_prefix_reuse E4_chunked_prefill

For each experiment:
  results/tables/<exp>_summary.csv   mean and 95% CI (Student-t over repeats) per config and level
  results/tables/<exp>_capacity.csv  users (or req/s) under each SLO, per config, with repeat spread
  results/figures/<exp>.png          throughput, p95 latency, TTFT p95 and TPOT vs level, one line per config
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import energy, slo, stats  # noqa: E402
from capbench.telemetry import level_cpu  # noqa: E402
from make_report_assets import INK, MARKERS, save, write_table  # noqa: E402  (shared style)

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
METRICS = ["req_per_s", "out_tokens_per_s", "ttft_p50", "ttft_p95", "lat_p50", "lat_p95", "lat_p99",
           "tpot_mean_ms", "itl_p50_ms", "itl_p99_ms", "in_flight_mean", "errors"] + \
          [f"goodput_{s.name}" for s in slo.ALL_SLOS] + \
          ["power_w", "j_per_request", "j_per_output_token", "output_tokens_per_j", "sm_clock_mhz", "power_capped_share",
           "cpu_total_pct", "cpu_busiest_core_pct", "cpu_server_pct", "cpu_client_pct"]


def load_all(runs_root: Path) -> pd.DataFrame:
    frames = []
    for lv in sorted(runs_root.glob("*/*/rep*/levels.csv")):
        rep_dir = lv.parent
        man = json.loads((rep_dir / "manifest.json").read_text())
        d = pd.read_csv(lv)
        try:  # energy and clocks from the run's GPU log (D2); absent for runs without telemetry
            e = energy.level_energy(rep_dir)
            if "power_w" in e:
                d = d.merge(e.drop(columns=["level_value"]), on="level", how="left")
        except Exception as ex:  # a malformed log must not stop the analysis
            print(f"   (no energy for {rep_dir}: {type(ex).__name__})")
        if (rep_dir / "cpu.csv").exists():  # CPU use of server and client (from session 4 on)
            try:
                d = d.merge(level_cpu(rep_dir), on="level", how="left")
            except Exception as ex:
                print(f"   (no CPU for {rep_dir}: {type(ex).__name__})")
        d["experiment"], d["config"], d["repeat"] = rep_dir.parts[-3], rep_dir.parts[-2], int(rep_dir.name[3:])
        d["mode"] = man["mode"]
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def reference_config(exp: str, configs: list[str]) -> str:
    """The experiment's first config in its matrix file is its baseline; fall back to alphabetical."""
    for f in sorted((ROOT / "configs").glob("*.json")):
        for e in json.loads(f.read_text()).get("experiments", []):
            if e["id"] == exp:
                for c in e["configs"]:
                    if c["name"] in configs:
                        return c["name"]
    return sorted(configs)[0]


def capacity_ci_table(runs_root: Path, exp: str, configs: list[str], n_boot: int) -> pd.DataFrame:
    """Capacity under each SLO with a hierarchical-bootstrap 95% CI (repeats, then requests)."""
    rows = []
    for cfg in configs:
        dirs = sorted((runs_root / exp / cfg).glob("rep*/levels.csv"))
        dirs = [d.parent for d in dirs]
        rec = {"config": cfg, "repeats": len(dirs)}
        for s in slo.ALL_SLOS:
            b = stats.capacity_bootstrap(dirs, s, n_boot=n_boot)
            lv = b["levels"]
            if np.isclose(b["capacity"], lv[-1]) and b["censored_high"]:
                rec[s.name] = f">= {lv[-1]:g}"
            elif np.isclose(b["capacity"], lv[0]) and b["ci_hi"] <= lv[0]:
                rec[s.name] = f"< {lv[0]:g}"
            else:
                rec[s.name] = f"{b['capacity']:.1f} [{b['ci_lo']:.1f}, {b['ci_hi']:.1f}]"
        rows.append(rec)
    return pd.DataFrame(rows)


def capacity_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cfg, rep), g in df.groupby(["config", "repeat"]):
        g = g.rename(columns={"level_value": "concurrency", "tpot_mean_ms": "tpot_mean_ms"})
        for s in slo.ALL_SLOS:
            users, how = slo.capacity(g, s)
            rows.append({"config": cfg, "repeat": rep, "slo": s.name, "users": users, "how": how})
    c = pd.DataFrame(rows)
    out = []
    for (cfg, s), g in c.groupby(["config", "slo"]):
        hows = set(g.how)
        val = g.users.mean()
        spread = g.users.max() - g.users.min()
        label = slo.format_capacity(val, "not reached" if hows == {"not reached"} else
                                    "below lowest level" if hows == {"below lowest level"} else "interpolated")
        out.append({"config": cfg, "slo": s, "capacity": label, "range_over_repeats": round(spread, 2),
                    "n_repeats": len(g)})
    return out and pd.DataFrame(out).pivot(index="config", columns="slo", values="capacity").reset_index()


def figure(exp: str, summ: pd.DataFrame, mode: str):
    panels = [("req_per_s", "Completed requests / s"), ("lat_p95", "p95 end-to-end latency (s)"),
              ("ttft_p95", "p95 TTFT (s)"), ("tpot_mean_ms", "Mean time per output token (ms)")]
    if "output_tokens_per_j" in summ and summ["output_tokens_per_j"].notna().any():
        panels.append(("output_tokens_per_j", "Output tokens per joule"))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 2.8))
    for (cfg, g), color, mk in zip(summ.groupby("config"), PALETTE, MARKERS * 2):
        g = g.sort_values("level_value")
        for ax, (m, lab) in zip(axes, panels):
            ax.errorbar(g.level_value, g[m], yerr=g[m + "_ci95"].fillna(0), color=color, marker=mk,
                        capsize=2, label=cfg if ax is axes[0] else None)
            ax.set(ylabel=lab, xlabel="Concurrent users" if mode == "closed" else "Arrival rate (req/s)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{exp}: mean of repeats, bars = 95% CI", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, exp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--n-boot", type=int, default=300, help="bootstrap resamples for capacity CIs (0 = skip)")
    ap.add_argument("--prefix", default="", help="prefix for output table/figure names (e.g. laptop_)")
    a = ap.parse_args()
    df = load_all(Path(a.runs))
    if df.empty:
        sys.exit("no finished runs found (expected results/runs/<exp>/<config>/rep<k>/levels.csv)")
    for exp, d in df.groupby("experiment"):
        if a.only and exp not in a.only:
            continue
        metrics = [m for m in METRICS if m in d.columns]
        summ = stats.across_repeats(d, ["config", "level_value"], metrics)
        cols = ["config", "level_value", "n_repeats"] + [c for m in ("req_per_s", "lat_p95", "ttft_p95", "tpot_mean_ms")
                                                         for c in (m, m + "_ci95", m + "_cv")]
        ecols = [c for m in ("power_w", "output_tokens_per_j", "j_per_request", "sm_clock_mhz", "power_capped_share")
                 for c in (m, m + "_ci95") if c in summ]
        if ecols:
            write_table(summ[["config", "level_value", "n_repeats"] + ecols].round(3), f"{a.prefix + exp}_energy",
                        f"{exp}: power, energy efficiency and clocks per level (active GPUs only), mean and 95% CI over repeats")
        ccols = [c for m in ("cpu_total_pct", "cpu_busiest_core_pct", "cpu_server_pct", "cpu_client_pct")
                 for c in (m, m + "_ci95") if c in summ]
        if ccols:
            write_table(summ[["config", "level_value", "n_repeats", "req_per_s"] + ccols].round(1), f"{a.prefix + exp}_cpu",
                        f"{exp}: CPU use per level in percent of one core (server process tree, load generator, "
                        "whole machine), mean and 95% CI over repeats")
        name = a.prefix + exp
        write_table(summ[cols].round(3), f"{name}_summary", f"{exp}: mean, 95% CI half-width and CV over repeats")
        if a.n_boot and d["mode"].iloc[0] == "closed":
            cap = capacity_ci_table(Path(a.runs), exp, sorted(d.config.unique()), a.n_boot)
            write_table(cap, f"{name}_capacity", f"{exp}: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)")
        figure(name, summ, d["mode"].iloc[0])
        noisy = summ[summ["req_per_s_cv"] > 0.05]
        med_cv = float(summ["req_per_s_cv"].median())
        print(f"{exp}: {d.config.nunique()} configs, {d.repeat.nunique()} repeats; "
              f"{len(noisy)} config-levels with throughput CV > 5%; median CV {med_cv:.1%} -> "
              f"{stats.repeats_needed(med_cv, 0.05)} repeats for a ±5% CI, {stats.repeats_needed(med_cv, 0.10)} for ±10%")
        # Every config against the experiment's baseline (first config in its matrix file), per level:
        # ratio with bootstrap CI, effect size (Hedges' g) and Welch p-value, reported together.
        ref = reference_config(exp, list(d.config.unique()))
        comp = []
        for cfg in [c for c in sorted(d.config.unique()) if c != ref]:
            for lvl in sorted(d.level_value.unique()):
                a_ = d[(d.config == ref) & (d.level_value == lvl)].req_per_s.to_numpy()
                b_ = d[(d.config == cfg) & (d.level_value == lvl)].req_per_s.to_numpy()
                if len(a_) and len(b_):
                    t = stats.welch_speedup(a_, b_)
                    r, lo, hi = stats.ratio_ci(a_, b_)
                    comp.append({"config": cfg, "vs": ref, "level": lvl, "throughput_ratio": round(r, 2),
                                 "ratio_ci95": f"[{lo:.2f}, {hi:.2f}]", "hedges_g": round(stats.hedges_g(a_, b_), 2),
                                 "p_welch": round(t["p_value"], 4), "n": f"{len(a_)}/{len(b_)}"})
        if comp:
            cdf = pd.DataFrame(comp)
            write_table(cdf, f"{name}_comparisons", f"{exp}: throughput vs {ref} (ratio, bootstrap CI, Hedges' g, Welch p)")
            print(cdf.to_string(index=False))


if __name__ == "__main__":
    main()
