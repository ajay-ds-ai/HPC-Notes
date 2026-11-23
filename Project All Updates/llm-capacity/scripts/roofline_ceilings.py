#!/usr/bin/env python3
"""G3 analysis: datasheet roofline vs measured ceilings, and where the serving engine sits against each.

Reads results/local_rtx3050ti/ceilings_laptop.csv and results/ceilings_t4.csv (whichever exist; made by
scripts/ceilings.py) plus each platform's frozen calibration, and writes
  results/tables/t19_ceilings.*      datasheet roof, measured ceilings, serving costs as % of each
  results/figures/f14_ceilings.*     one roofline panel per GPU: datasheet roof, measured ceilings,
                                     the model's decode GEMM as batch grows (the batch-size lever)

Serving operating points come from the calibration, not from new runs:
  prefill linear throughput  2 x non-embedding params / c1        (FLOP/s)
  decode weight streaming    weight bytes per step / t_w          (bytes/s)
"""
from __future__ import annotations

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

from capbench.specs import GPUS, QWEN25  # noqa: E402
from make_report_assets import BLUE, GRID, INK, INK2, ORANGE, save, write_table  # noqa: E402

PLATFORMS = [
    ("RTX 3050 Ti Laptop", "RTX3050TiLaptop", ROOT / "results" / "local_rtx3050ti" / "ceilings_laptop.csv",
     ROOT / "results" / "local_rtx3050ti" / "calibration_RTX3050TiLaptop.json"),
    ("Tesla T4", "T4", ROOT / "results" / "ceilings_t4.csv", ROOT / "results" / "calibration_T4.json"),
]


def main():
    rows, panels = [], []
    for label, gpu_key, csv_path, cal_path in PLATFORMS:
        if not csv_path.exists():
            continue
        c = pd.read_csv(csv_path)
        g = GPUS[gpu_key]
        cal = json.loads(cal_path.read_text())
        m = QWEN25[cal["model"]]
        gemm_peak = c[c.kind == "gemm"].tflops.max() * 1e12
        bw_copy = c[c.kind == "stream_copy"].gbps.iloc[0] * 1e9
        bw_read = c[c.kind == "stream_read"].gbps.iloc[0] * 1e9
        bw = max(bw_copy, bw_read)
        aligned = c[(c.kind == "gemm") & (c.m == 4096)].tflops.iloc[0]
        odd = c[(c.kind == "gemm") & (c.m.isin([4095, 4097]))].tflops.mean()
        prefill = 2 * m.params_non_embedding / cal["prefill_per_token_s"]
        decode_bw = m.weight_bytes_read_per_decode_step() / cal["weight_stream_s"]
        rows.append({
            "GPU": label, "Model": m.name,
            "Datasheet FP16 (TFLOP/s)": round(g.peak_fp16_tensor_flops / 1e12, 1),
            "Measured GEMM (TFLOP/s)": round(gemm_peak / 1e12, 1),
            "Datasheet BW (GB/s)": round(g.mem_bw_bytes / 1e9),
            "Measured BW (GB/s)": round(bw / 1e9),
            "Odd-size GEMM penalty (%)": round(100 * (1 - odd / aligned), 1),
            "Prefill (TFLOP/s)": round(prefill / 1e12, 1),
            "Prefill % datasheet / measured": f"{100 * prefill / g.peak_fp16_tensor_flops:.0f} / {100 * prefill / gemm_peak:.0f}",
            "Decode BW (GB/s)": round(decode_bw / 1e9),
            "Decode % datasheet / measured": f"{100 * decode_bw / g.mem_bw_bytes:.0f} / {100 * decode_bw / bw:.0f}",
        })
        panels.append((label, g, gemm_peak, bw, c[c.kind == "decode"], prefill, decode_bw, m))
    if not rows:
        sys.exit("no ceilings CSV found (run scripts/ceilings.py)")
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    write_table(t, "t19_ceilings", "Datasheet roofline vs measured ceilings, and the serving engine as a share of each "
                "(prefill linear throughput and decode weight streaming from the frozen calibrations)")

    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 3.3), squeeze=False)
    for ax, (label, g, peak, bw, dec, prefill, decode_bw, m) in zip(axes[0], panels):
        x = np.logspace(-0.5, 3.5, 200)
        ax.plot(x, np.minimum(g.peak_fp16_tensor_flops, x * g.mem_bw_bytes) / 1e12, color=INK2, lw=1.2,
                ls="--", label="datasheet roof")
        ax.plot(x, np.minimum(peak, x * bw) / 1e12, color=INK, lw=2, label="measured ceilings")
        ax.plot(dec.intensity, dec.tflops, color=BLUE, marker="o", ms=4, lw=1.5,
                label=f"decode GEMM, batch 1-{int(dec.m.max())}")
        for _, r in dec.iterrows():
            if r.m in (1, 16, 128, 512):
                ax.annotate(f"B={int(r.m)}", (r.intensity, r.tflops), textcoords="offset points", xytext=(4, -10),
                            fontsize=6, color=INK2)
        # Decode weight streaming at batch 1: intensity ~ 1 FLOP/byte (2 FLOPs per 2-byte weight).
        ax.scatter([1.0], [decode_bw / 1e12], color=ORANGE, marker="s", s=30, zorder=4, label="served decode (t_w)")
        ax.axhline(prefill / 1e12, color=ORANGE, lw=1, ls=":", label="served prefill (c1)")
        ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)", ylabel="TFLOP/s", title=label)
        ax.grid(True, which="major", color=GRID, lw=0.6)
    axes[0][0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    save(fig, "f14_ceilings")


if __name__ == "__main__":
    main()
