#!/usr/bin/env python3
"""G1: fit the Universal Scalability Law to every closed-loop throughput curve with >= 4 load levels.

    python scripts/usl_analysis.py      # -> results/tables/t20_usl.*, results/figures/f15_usl.*

Inputs are the repeat means in results/tables/<exp>_summary.csv (T4) and laptop_<exp>_summary.csv
(laptop). lambda is fixed to the measured single-user throughput when the curve has N = 1, otherwise fitted.
Karp-Flatt e(N) is reported at the lowest and highest N > 1 where X(1) is known: rising e(N) means
overhead that grows with load, flat e(N) a fixed serial bottleneck.
"""
from __future__ import annotations

import math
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

from capbench.usl import fit_usl, karp_flatt, usl  # noqa: E402
from make_report_assets import AQUA, BLUE, INK2, MAGENTA, ORANGE, YELLOW, save, write_table  # noqa: E402

TABLES = ROOT / "results" / "tables"
# Curves shown in the figure: (platform, experiment, config, label)
HIGHLIGHT = [
    ("laptop", "L14b_quiet", "doc0", "laptop chat, penalty on"),
    ("laptop", "L14d_no_penalty", "doc0-nopenalty", "laptop chat, penalty off"),
    ("T4", "E3_prefix_reuse", "ON-reuse0", "T4 docs, no reuse"),
    ("T4", "E3_prefix_reuse", "ON-reuse100", "T4 docs, full reuse"),
    ("T4", "E2_baseline_ladder", "hf-static16-chat", "T4 chat, HF static batching"),
]
COLORS = [ORANGE, BLUE, YELLOW, AQUA, MAGENTA]


def curves():
    for path in sorted(TABLES.glob("*_summary.csv")):
        platform = "laptop" if path.name.startswith("laptop_") else "T4"
        exp = path.name.removeprefix("laptop_").removesuffix("_summary.csv")
        if not exp[:1] in "EL" or exp.startswith(("E1_", "L1_", "E8", "E11")):  # calibration, open loop, multi-GPU
            continue
        d = pd.read_csv(path)
        for cfg, g in d.groupby("config"):
            g = g.sort_values("level_value")
            if len(g) >= 4 and g.req_per_s.gt(0).all():
                yield platform, exp, cfg, g.level_value.to_numpy(float), g.req_per_s.to_numpy(float)


def main():
    rows, fits = [], {}
    for platform, exp, cfg, n, x in curves():
        lam = float(x[0]) if n[0] == 1 else None
        f = fit_usl(n, x, lam)
        fits[(platform, exp, cfg)] = (n, x, f)
        kf = karp_flatt(n, x, x[0]) if n[0] == 1 else np.full(len(n), np.nan)
        kf_valid = kf[~np.isnan(kf)]
        rows.append({"Platform": platform, "Experiment": exp, "Config": cfg, "Levels": f"{int(n[0])}-{int(n[-1])}",
                     "lambda (req/s)": round(f.lam, 3), "sigma": round(f.sigma, 4), "kappa": f"{f.kappa:.1e}",
                     "N* (peak)": "inf" if math.isinf(f.n_star) else round(f.n_star), "X max": round(f.x_max, 2),
                     "Fit error (%)": round(f.mape, 1),
                     "Karp-Flatt e (low -> high N)": f"{kf_valid[0]:.3f} -> {kf_valid[-1]:.3f}" if len(kf_valid) else "-"})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    write_table(t, "t20_usl", "Universal Scalability Law fitted to every closed-loop throughput curve (sigma: contention, "
                "kappa: coherency; N* = sqrt((1-sigma)/kappa) is the load of peak throughput) and Karp-Flatt serial fraction")

    key = [("T4", "E2_baseline_ladder", "hf-serial-doc"), ("T4", "E2_baseline_ladder", "hf-static16-chat"),
           ("T4", "E2_baseline_ladder", "vllm-chat"), ("T4", "E2_baseline_ladder", "vllm-doc"),
           ("T4", "E3_prefix_reuse", "ON-reuse0"), ("T4", "E3_prefix_reuse", "ON-reuse50"),
           ("T4", "E3_prefix_reuse", "ON-reuse100"), ("laptop", "L14b_quiet", "doc0"),
           ("laptop", "L14d_no_penalty", "doc0-nopenalty")]
    sel = pd.concat([t[(t.Platform == p) & (t.Experiment == e) & (t.Config == c)] for p, e, c in key])
    write_table(sel.drop(columns=["Experiment"]), "t20b_usl_key",
                "USL parameters for the key curves (full table: t20_usl)")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for (platform, exp, cfg, label), color in zip(HIGHLIGHT, COLORS):
        if (platform, exp, cfg) not in fits:
            continue
        n, x, f = fits[(platform, exp, cfg)]
        xs = np.logspace(0, np.log10(max(n.max(), 256)), 200)
        ax.plot(n, x, "o", color=color, ms=5)
        ax.plot(xs, usl(xs, f.lam, f.sigma, f.kappa), color=color, lw=1.6,
                label=f"{label}: σ={f.sigma:.3f}, κ={f.kappa:.1e}" + ("" if math.isinf(f.n_star) else f", N*={f.n_star:.0f}"))
    ax.set(xscale="log", xlabel="Concurrent users N", ylabel="Throughput (req/s)",
           title="Universal Scalability Law fits (points: measured)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.grid(True, color="#e4e3df", lw=0.6)
    ax.tick_params(colors=INK2)
    save(fig, "f15_usl")


if __name__ == "__main__":
    main()
