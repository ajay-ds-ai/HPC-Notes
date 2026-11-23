#!/usr/bin/env python3
"""G3: empirical ceilings below the roof (Week 12, hierarchical roofline / "ceilings below peak").

A datasheet roofline says what the silicon could do; this measures what it does for the operations an
LLM actually runs, so the serving numbers can be read as a share of ACHIEVABLE performance:

  gemm     FP16 tensor-core GEMM (FP32 accumulate) at square sizes, including sizes that are not a
           multiple of 64 (tile / wave quantisation leaves partial tiles and idle SMs on the last wave)
  decode   the model's own decode GEMMs: [batch x d_model] @ [d_model x d_ff] for batch 1..512, i.e. the
           batch-size lever: arithmetic intensity grows with batch until the GEMM crosses the ridge
  stream   DRAM bandwidth: device copy (read + write) and a read-only reduction over 512 MiB

All timings use CUDA events after warm-up, median of repeats. Writes one CSV row per measurement.

    python scripts/ceilings.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/ceilings_t4.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench.specs import QWEN25  # noqa: E402


def time_ms(fn, warmup=5, reps=20) -> float:
    for _ in range(warmup):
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


def gemm_row(kind, m, k, n, dtype=torch.float16):
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    w = torch.randn(k, n, device="cuda", dtype=dtype)
    ms = time_ms(lambda: x @ w)
    flops = 2 * m * k * n
    bytes_ = (m * k + k * n + m * n) * x.element_size()  # compulsory traffic: inputs once, output once
    return {"kind": kind, "m": m, "k": k, "n": n, "ms": ms, "tflops": flops / ms / 1e9,
            "gbps": bytes_ / ms / 1e6, "intensity": flops / bytes_}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--stream-mib", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = QWEN25[a.model]
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False  # FP32 accumulate, as PyTorch serves
    rows = []
    for s in (1024, 2048, 4096, 4095, 4097, 4160, 8192):
        rows.append(gemm_row("gemm", s, s, s))
    # L6: number formats vs hardware. FP16 runs on tensor cores on both GPUs; BF16 and TF32 tensor-core paths
    # exist on Ampere (sm_86) but not Turing (sm_75); FP32 without TF32 uses the ordinary CUDA cores.
    for label, dtype, tf32 in (("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
                               ("tf32", torch.float32, True), ("fp32", torch.float32, False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        try:
            r = gemm_row(f"dtype_{label}", 4096, 4096, 4096, dtype)
        except RuntimeError as e:  # format not supported by this GPU / library
            r = {"kind": f"dtype_{label}", "m": 4096, "k": 4096, "n": 4096, "ms": float("nan"), "tflops": float("nan"),
                 "gbps": float("nan"), "intensity": float("nan"), "error": str(e)[:60]}
        rows.append(r)
    torch.backends.cuda.matmul.allow_tf32 = False
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        rows.append(gemm_row("decode", b, spec.d_model, spec.d_ff))
    n = a.stream_mib * 2 ** 20 // 4
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    ms = time_ms(lambda: dst.copy_(src))
    rows.append({"kind": "stream_copy", "m": n, "k": 0, "n": 0, "ms": ms, "tflops": 0.0,
                 "gbps": 2 * n * 4 / ms / 1e6, "intensity": 0.0})
    ms = time_ms(lambda: src.sum())
    rows.append({"kind": "stream_read", "m": n, "k": 0, "n": 0, "ms": ms, "tflops": 0.0,
                 "gbps": n * 4 / ms / 1e6, "intensity": 0.0})
    name = torch.cuda.get_device_name()
    for r in rows:
        r["device"] = name
        r["model"] = a.model
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['kind']:12s} m={r['m']:<9} k={r['k']:<5} n={r['n']:<5} {r['ms']:8.3f} ms "
              f"{r['tflops']:7.2f} TFLOP/s {r['gbps']:7.1f} GB/s  I={r['intensity']:.1f}")


if __name__ == "__main__":
    main()
