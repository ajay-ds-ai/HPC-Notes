#!/usr/bin/env python3
"""Strong/weak scaling, Amdahl and the first-principles TP model for E11 (1 vs 2 T4s).

    python scripts/scaling_analysis.py                 # reads results/runs/E11_two_gpus
    python scripts/scaling_analysis.py --runs <dir> --experiment E11_two_gpus

Outputs results/tables/e11_strong_scaling.*, e11_weak_scaling.*, e11_tp_vs_model.* and
results/figures/f10_scaling.{png,pdf}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_runs import METRICS, load_all  # noqa: E402
from capbench import scaling, specs, stats  # noqa: E402
from make_report_assets import AQUA, BLUE, GRID, INK, INK2, ORANGE, save, write_table  # noqa: E402

FAMILIES = [("tp2", "Tensor parallel (TP=2)", BLUE, "o"), ("dp2-rr", "2 replicas, round-robin", ORANGE, "s"),
            ("dp2-jsq", "2 replicas, join-shortest-queue", AQUA, "^")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--experiment", default="E11_two_gpus")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    a = ap.parse_args()
    df = load_all(Path(a.runs))
    df = df[df.experiment == a.experiment] if not df.empty else df
    if df.empty:
        sys.exit(f"no runs for {a.experiment} under {a.runs}")
    summ = stats.across_repeats(df, ["config", "level_value"], [m for m in METRICS if m in df.columns])

    strong, weak, lat = [], [], []
    for wl in ("doc", "chat"):
        single = f"single-{wl}"
        for fam, *_ in FAMILIES:
            multi = f"{fam}-{wl}"
            if multi not in set(summ.config) or single not in set(summ.config):
                continue
            strong.append(scaling.strong_scaling(summ, single, multi).assign(workload=wl))
            weak.append(scaling.weak_scaling(summ, single, multi).assign(workload=wl))
            if fam == "tp2":
                r = scaling.latency_speedup(summ, single, multi)
                if r:
                    lat.append({**r, "workload": wl})
    strong = pd.concat(strong, ignore_index=True) if strong else pd.DataFrame()
    weak = pd.concat(weak, ignore_index=True) if weak else pd.DataFrame()
    if not strong.empty:
        write_table(strong.round(3), "e11_strong_scaling", "Strong scaling: same offered load on 1 vs 2 T4s (speed-up and efficiency)")
    if not weak.empty:
        write_table(weak.round(3), "e11_weak_scaling", "Weak scaling: 2 T4s at twice the users of 1 T4 (efficiency 1.0 = perfect)")

    # Measured TP single-request speed-up vs the first-principles communication model (both links).
    m = specs.QWEN25[a.model]
    if lat:
        rows = []
        single_doc = summ[(summ.config == "single-doc") & (summ.level_value == 1)]
        prompt = int(df[df.config == "single-doc"].prompt_tokens_mean.median()) if "prompt_tokens_mean" in df else 1540
        for r in lat:
            row = {"workload": r["workload"], "measured_prefill_speedup": r.get("prefill_speedup"),
                   "amdahl_serial_fraction_prefill": r.get("prefill_serial_fraction"),
                   "measured_decode_speedup": r.get("decode_speedup"),
                   "amdahl_serial_fraction_decode": r.get("decode_serial_fraction")}
            if r["workload"] == "doc" and not single_doc.empty:
                t_pf = float(single_doc.ttft_p50.iloc[0])
                t_dec = float(single_doc.tpot_mean_ms.iloc[0]) / 1e3
                links = dict(specs.LINKS)
                fit = ROOT / "results" / "allreduce_t4_fit.json"  # G4: the link measured on this VM
                if fit.exists():
                    f = json.loads(fit.read_text())
                    # fitted alpha is per ring step; LinkSpec.latency_s is per all-reduce = 2(p-1) steps
                    links["pcie_measured"] = specs.LinkSpec("PCIe, measured (alpha-beta fit)", f["beta_Bps"],
                                                            2 * (f["world"] - 1) * f["alpha_s"])
                for key, link in links.items():
                    row[f"model_prefill_{key}"] = specs.tp_predicted_speedup(m, link, t_pf, prompt)
                    row[f"model_decode_{key}"] = specs.tp_predicted_speedup(m, link, t_dec, 1)
            rows.append(row)
        write_table(pd.DataFrame(rows).round(3), "e11_tp_vs_model",
                    "Tensor parallelism: measured single-request speed-up, Amdahl serial fraction, and the PCIe communication model")
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    # Figure: strong-scaling efficiency vs load (left), weak-scaling efficiency vs users per GPU (right).
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for fam, label, color, mk in FAMILIES:
        for wl, ls in (("doc", "-"), ("chat", "--")):
            s = strong[(strong.config == f"{fam}-{wl}")] if not strong.empty else strong
            w = weak[(weak.config == f"{fam}-{wl}")] if not weak.empty else weak
            if len(s):
                axes[0].plot(s.level, s.efficiency, color=color, marker=mk, linestyle=ls, label=f"{label}, {wl}")
            if len(w):
                axes[1].plot(w.users_per_gpu, w.weak_efficiency, color=color, marker=mk, linestyle=ls)
    for ax, title, xl in ((axes[0], "Strong scaling", "Concurrent users (same load on 1 and 2 GPUs)"),
                          (axes[1], "Weak scaling", "Users per GPU")):
        ax.axhline(1.0, color=INK2, linewidth=1)
        ax.axhline(0.5, color=GRID, linewidth=1)
        top = max([1.2] + [float(v) * 1.1 for v in (strong.get("efficiency", pd.Series(dtype=float)).tolist()
                                                      + weak.get("weak_efficiency", pd.Series(dtype=float)).tolist())])
        ax.set(xscale="log", ylim=(0, top), xlabel=xl, ylabel="Parallel efficiency", title=title)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.suptitle("2 x T4 over PCIe: efficiency 1.0 = perfect; 0.5 = the second GPU adds nothing",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "f10_scaling")
    if not strong.empty:
        print(strong.round(3).to_string(index=False))
    if not weak.empty:
        print(weak.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
