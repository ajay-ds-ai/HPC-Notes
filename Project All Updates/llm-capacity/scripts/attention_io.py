#!/usr/bin/env python3
"""L7: IO-aware attention (Week 12, FlashAttention): predicted vs measured, by sequence length.

Prefill self-attention of one sequence (causal), with the model's head shape, through PyTorch's three SDPA
kernels: "math" (materialises the score matrix S = QK^T and P = softmax(S) in GPU DRAM), "efficient" (memory-
efficient tiled kernel) and "flash" (FlashAttention-2; Ampere and newer only, so not on the T4).

Prediction (written into the same table, from first principles, nothing fitted):
  FLOPs        4 * heads * L^2 * d / 2          (QK^T and PV, causal half)
  bytes, flash  2 bytes * 4 * heads * L * d      (read Q, K, V, write O once)
  bytes, math   flash bytes + heads * L^2 * (2 + 4 + 4 + 2 + 2)   (write S fp16, softmax reads/writes in fp32,
               write P fp16, read P for PV): the L^2 terms dominate
  time         max(FLOPs / measured GEMM ceiling, bytes / measured DRAM ceiling)
Expected: math time and memory grow ~L^2 and lose to flash/efficient by a widening margin; flash stays
compute-bound with memory ~L.

    python scripts/attention_io.py --model Qwen/Qwen2.5-0.5B-Instruct --ceilings results/local_rtx3050ti/ceilings_laptop.csv \
        --out results/local_rtx3050ti/attention_io.csv
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench.specs import QWEN25  # noqa: E402

BACKENDS = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}


def timed(fn, reps=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--lengths", default="512,1024,2048,4096")
    ap.add_argument("--ceilings", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = QWEN25[a.model]
    h, d = m.n_heads, m.head_dim
    c = pd.read_csv(a.ceilings)
    peak = c[c.kind.isin(["gemm", "dtype_fp16"])].tflops.max() * 1e12
    bw = c[c.kind.str.startswith("stream")].gbps.max() * 1e9
    rows = []
    for L in (int(x) for x in a.lengths.split(",")):
        q, k, v = (torch.randn(1, h, L, d, device="cuda", dtype=torch.float16) for _ in range(3))
        flops = 4 * h * L * L * d / 2
        flash_bytes = 2 * 4 * h * L * d
        math_bytes = flash_bytes + h * L * L * (2 + 4 + 4 + 2 + 2)
        for name, backend in BACKENDS.items():
            pred_bytes = math_bytes if name == "math" else flash_bytes
            row = {"L": L, "kernel": name, "pred_ms": 1e3 * max(flops / peak, pred_bytes / bw),
                   "pred_extra_MB": (h * L * L * (2 + 4) / 1e6) if name == "math" else 0.0}
            try:
                with sdpa_kernel(backend):
                    fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)  # noqa: E731
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    fn()
                    torch.cuda.synchronize()
                    row["extra_MB"] = (torch.cuda.max_memory_allocated() - base) / 1e6
                    row["ms"] = timed(fn)
                    row["TFLOPs"] = flops / row["ms"] / 1e9
            except RuntimeError as e:  # e.g. flash not available on this GPU
                row["error"] = str(e).split("\n")[0][:60]
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df["device"] = torch.cuda.get_device_name()
    df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
