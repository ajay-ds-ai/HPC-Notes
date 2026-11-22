#!/usr/bin/env python3
"""D5: closed-form MVA vs simulator vs measurement, on both platforms.

T4: the 15 Nov smoke-test runs (legacy calibration). Laptop: L3 prefix-reuse runs from the new harness,
whose per-request logs give true mean latencies (what MVA predicts), with the frozen laptop calibration.

    python scripts/mva_validation.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import calibrate_runs, legacy, mva, stats  # noqa: E402
from capbench.model import Calibration, simulate_run, workload_for  # noqa: E402
from capbench.simulator import simulate_closed_loop  # noqa: E402
from make_report_assets import BLUE, INK, INK2, ORANGE, save, write_table  # noqa: E402


def load_cal(path: Path) -> Calibration:
    raw = json.loads(path.read_text())
    return Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})


def t4_rows():
    cal = load_cal(ROOT / "results" / "calibration_legacy.json")
    df = legacy.load_legacy()
    rows = []
    for run in df.run.unique():
        d = df[df.run == run].reset_index(drop=True)
        w, caching = workload_for(d), bool(d.prefix_caching.iloc[0])
        tab = mva.mva(cal, w, int(d.concurrency.max()), caching).set_index("n")
        sim = simulate_run(cal.engine(), d, measure="steady")
        for i, r in d.iterrows():
            n = int(r.concurrency)
            rows.append({"platform": "T4", "run": run, "N": n, "X_meas": r.req_per_s, "X_mva": tab.loc[n, "X"],
                         "X_sim": sim.req_per_s[i], "R_meas": r.lat_p50, "R_meas_kind": "p50 (legacy harness)",
                         "R_mva": tab.loc[n, "R"]})
    return rows


def laptop_rows():
    res = ROOT / "results" / "local_rtx3050ti"
    cal = load_cal(res / "calibration_RTX3050TiLaptop.json")
    runs = calibrate_runs.load_runs(res, "L3_prefix_reuse")
    rows = []
    for (cfg, rep), g in runs.groupby(["config", "repeat"]):
        req = stats.load_requests(res / "runs" / "L3_prefix_reuse" / cfg / f"rep{rep}")
        man = json.loads((res / "runs" / "L3_prefix_reuse" / cfg / f"rep{rep}" / "manifest.json").read_text())
        for _, r in g.iterrows():
            meta = next(m for m in man["levels_meta"] if m["level_value"] == r.level_value)
            w0 = meta["level_start"] + meta["warmup_s"]
            sel = req[(req.level == meta["level"]) & req.ok & (req.t_send >= w0) & (req.t_send < w0 + meta["measure_s"])]
            w = calibrate_runs.workload_of(r)
            n = int(r.level_value)
            tab = mva.mva(cal, w, n, bool(r.caching)).set_index("n")
            sim = simulate_closed_loop(cal.engine(), w, n, bool(r.caching), n_requests=300, measure="steady")
            rows.append({"platform": "RTX 3050 Ti", "run": f"{cfg} rep{rep}", "N": n, "X_meas": r.req_per_s,
                         "X_mva": tab.loc[n, "X"], "X_sim": sim.throughput_rps, "R_meas": float(sel.latency.mean()),
                         "R_meas_kind": "mean (new harness)", "R_mva": tab.loc[n, "R"], "R_sim": float(sim.latency.mean())})
    return rows


def main():
    v = pd.DataFrame(t4_rows() + laptop_rows())
    for m in ("X_mva", "X_sim"):
        v[m + "_err"] = 100 * (v[m] - v.X_meas) / v.X_meas
    v["R_mva_err"] = 100 * (v.R_mva - v.R_meas) / v.R_meas
    summary = v.groupby(["platform", "R_meas_kind"])[["X_mva_err", "X_sim_err", "R_mva_err"]].apply(
        lambda x: x.abs().median()).round(1).reset_index()
    summary.columns = ["Platform", "Latency compared with", "MVA throughput MdAPE", "Simulator throughput MdAPE",
                       "MVA latency MdAPE"]
    print(summary.to_string(index=False))
    write_table(summary, "t12_mva_validation", "Closed-form MVA vs simulator vs measurement (median absolute % error)")
    v.to_csv(ROOT / "results" / "mva_validation.csv", index=False)

    cal = load_cal(ROOT / "results" / "calibration_legacy.json")
    d = legacy.load_legacy()
    t0 = time.perf_counter()
    for _ in range(100):
        mva.mva(cal, workload_for(d[d.run == "kaggle_t4_longunique2"]), 80, True)
    print(f"MVA: {1e3 * (time.perf_counter() - t0) / 100:.1f} ms for N = 1..80")

    # Figure: unique long documents on the T4, MVA curve vs measurement and the asymptotic bounds.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    lu = d[d.run.isin(["kaggle_t4_longunique_low", "kaggle_t4_longunique2"])].sort_values("concurrency")
    w = workload_for(d[d.run == "kaggle_t4_longunique2"])
    tab = mva.mva(cal, w, 80, True)
    x_max = mva.service_rate(cal, w, 256, True)
    for ax, ycol, meas, label in [(axes[0], "X", "req_per_s", "Requests / s"), (axes[1], "R", "lat_p50", "Latency (s)")]:
        ax.plot(tab.n, tab[ycol], color=BLUE, label="MVA (closed form)")
        ax.plot(lu.concurrency, lu[meas], color=ORANGE, marker="s", linestyle="none", label="measured")
        ax.set(xlabel="Concurrent users", ylabel=label)
    axes[0].axhline(x_max, color=INK2, linestyle="--", linewidth=1)
    axes[0].text(78, x_max * 0.93, "GPU service rate at full batch", ha="right", fontsize=7, color=INK2)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Unique 1,408-token documents on a T4: exact MVA with a load-dependent GPU", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "f11_mva")


if __name__ == "__main__":
    main()
