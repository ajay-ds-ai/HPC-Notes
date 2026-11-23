#!/usr/bin/env python3
"""L3: the same model on the CPU, thread placement vs scaling, and the CPU roofline (Weeks 3-4; "Node vs GPU").

WSL exposes 2 physical cores x 2 hyperthreads of the laptop's Ryzen 9 5900HX (CPUs 0,1 = core 0; 2,3 = core 1).
Each placement runs in its own process pinned with taskset, torch.set_num_threads matching the CPU count:
  ceilings  FP32 GEMM 1024^3 (GFLOP/s) and a 512 MiB tensor copy (GB/s, read + write)
  model     Qwen2.5-0.5B in FP32 on the CPU: prefill of 256 tokens, then greedy decode (ms per token)
Note: inside a VM (WSL2 / Hyper-V, and cloud VMs such as Kaggle's) the core/thread layout is virtual; the
hypervisor schedules vCPUs over host threads freely, so "same core" pinning in the guest need not share a host core.
Expected before measuring: compute (GEMM, prefill) ~2x on two separate cores, little from hyperthreads (siblings
share the core's FMA units); decode is memory-bound: ms/token -> weight bytes / copy bandwidth, improving with
threads only while one core cannot saturate DRAM.

    python scripts/cpu_scaling.py --out results/local_rtx3050ti/cpu_scaling.csv     # runs every placement
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PLACEMENTS = [("1 thread", "0"), ("2 threads, same core (SMT)", "0,1"), ("2 threads, separate cores", "0,2"),
              ("4 threads (2 cores x SMT)", "0,1,2,3")]


def measure(model_id: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    n = len(os.sched_getaffinity(0))
    torch.set_num_threads(n)
    out = {"threads": n}
    a = torch.randn(1024, 1024)
    for _ in range(3):
        a @ a
    t = time.perf_counter()
    for _ in range(10):
        a @ a
    out["gemm_gflops"] = 10 * 2 * 1024 ** 3 / (time.perf_counter() - t) / 1e9
    src = torch.randn(128 * 2 ** 20)  # 512 MiB of FP32
    dst = torch.empty_like(src)
    dst.copy_(src)
    t = time.perf_counter()
    for _ in range(5):
        dst.copy_(src)
    out["copy_GBps"] = 5 * 2 * src.numel() * 4 / (time.perf_counter() - t) / 1e9
    src.sum()
    t = time.perf_counter()
    for _ in range(5):
        src.sum()
    out["read_GBps"] = 5 * src.numel() * 4 / (time.perf_counter() - t) / 1e9  # read-only stream: what decode does
    del src, dst
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    out["weight_GB"] = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    ids = torch.randint(100, 5000, (1, 256))
    with torch.inference_mode():
        model(ids[:, :16], use_cache=True)  # warm-up
        t = time.perf_counter()
        o = model(ids, use_cache=True)
        out["prefill256_ms"] = 1e3 * (time.perf_counter() - t)
        cache, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
        steps, t = 24, time.perf_counter()
        for _ in range(steps):
            o = model(tok, past_key_values=cache, use_cache=True)
            cache, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
        out["decode_ms"] = 1e3 * (time.perf_counter() - t) / steps
    out["decode_floor_ms"] = 1e3 * out["weight_GB"] / out["read_GBps"]  # every weight read once per token
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(measure(a.model)))
        return
    import pandas as pd
    rows = []
    for label, cpus in PLACEMENTS:
        env = {**os.environ, "OMP_NUM_THREADS": str(len(cpus.split(","))), "MKL_NUM_THREADS": str(len(cpus.split(",")))}
        r = subprocess.run(["taskset", "-c", cpus, sys.executable, __file__, "--one", "--model", a.model],
                           capture_output=True, text=True, env=env)
        line = [x for x in r.stdout.splitlines() if x.startswith("{")]
        if not line:
            print(label, "failed:", r.stderr[-300:])
            continue
        rows.append({"placement": label, "cpus": cpus, **json.loads(line[-1])})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    for col in ("gemm_gflops", "copy_GBps", "read_GBps"):
        df[col + "_speedup"] = df[col] / base[col]
    for col in ("prefill256_ms", "decode_ms"):
        df[col + "_speedup"] = base[col] / df[col]
    p = df.threads.astype(float)
    with pd.option_context("mode.chained_assignment", None):  # Karp-Flatt serial fraction of prefill
        df["prefill_karp_flatt"] = ((1 / df.prefill256_ms_speedup - 1 / p) / (1 - 1 / p)).where(p > 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
