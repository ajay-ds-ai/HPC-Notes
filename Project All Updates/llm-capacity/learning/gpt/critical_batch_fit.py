#!/usr/bin/env python3
"""M11a analysis: combine the learning-rate sweeps, keep the fastest run per batch size, fit McCandlish's
steps/examples trade-off, and draw it next to hardware efficiency.

    python learning/gpt/critical_batch_fit.py      # -> results/tables/t24_critical_batch.*, results/figures/f18_critical_batch.*
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from critical_batch import fit  # noqa: E402
from make_report_assets import BLUE, INK2, ORANGE, save, write_table  # noqa: E402

RES = ROOT / "results" / "learning"
CTX = 128


def main():
    runs = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("m11a_critical_batch*.csv"))], ignore_index=True)
    runs = runs[runs.reached]
    best = runs.sort_values("steps").groupby("B", as_index=False).first().sort_values("B")
    lr_grid = runs.groupby("B").lr.agg(["min", "max"])
    best["lr_at_grid_edge"] = [lr in (lr_grid.loc[b, "min"], lr_grid.loc[b, "max"]) for b, lr in zip(best.B, best.lr)]
    smin, bcrit, emin = fit(best)
    t = best[["B", "lr", "lr_at_grid_edge", "steps", "examples", "best_val", "mfu_pct_of_17.7TF"]].copy()
    t["tokens_per_step"] = t.B * CTX
    t["fit_steps"] = (smin * (1 + bcrit / t.B)).round()
    print(t.round(4).to_string(index=False))
    print(f"Smin {smin:.0f} steps, Emin {emin:.0f} sequences, B_crit {bcrit:.1f} sequences ({bcrit * CTX:.0f} tokens)")
    (RES / "m11a_critical_batch_fit.txt").write_text(
        f"Smin {smin:.1f}\nEmin {emin:.1f}\nBcrit_sequences {bcrit:.2f}\nBcrit_tokens {bcrit * CTX:.0f}\n"
        f"runs {len(runs)}\n")
    write_table(t.rename(columns={"mfu_pct_of_17.7TF": "MFU %"}).round(4), "t24_critical_batch",
                f"Critical batch size (char-level GPT on the course notes, val loss <= 2.0): fastest run per batch size; "
                f"fit Smin = {smin:.0f} steps, Emin = {emin:.0f} sequences, B_crit = {bcrit:.0f} sequences")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    e = np.linspace(emin * 1.02, best.examples.max() * 1.3, 200)
    ax.plot(e, smin / (1 - emin / e), color=INK2, lw=1.2, label="fit: (S/Smin-1)(E/Emin-1)=1")
    ax.scatter(best.examples, best.steps, color=BLUE, zorder=3)
    for _, r in best.iterrows():
        ax.annotate(f"B={int(r.B)}", (r.examples, r.steps), textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax.set(xscale="log", yscale="log", xlabel="Examples (sequences) to target", ylabel="Optimiser steps to target")
    ax.legend(frameon=False, fontsize=7)
    ax2 = axes[1]
    ax2.plot(best.B, best["mfu_pct_of_17.7TF"], marker="o", color=ORANGE, label="hardware: MFU %")
    ax2.axvline(bcrit, color=INK2, ls="--", lw=1)
    ax2.text(bcrit * 1.05, 2, f"B_crit = {bcrit:.0f}", fontsize=7, color=INK2)
    ax2.set(xscale="log", xlabel="Batch size (sequences of 128)", ylabel="MFU % of measured FP16 ceiling")
    ax2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "f18_critical_batch")


if __name__ == "__main__":
    main()
