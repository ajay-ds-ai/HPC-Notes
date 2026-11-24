#!/usr/bin/env python3
"""N5: the MFU playbook of the course's Week 12 case study, applied to our GPT one change at a time.

The 25.6M-parameter GPT (d = 512, 8 layers, 256-token sequences) is trained for a few steps per stage; each stage keeps
every earlier change and adds one:
  0 naive         fp32, batch 8, tokens made with numpy on the CPU and copied from pageable memory each step,
                  AdamW without foreach (one small kernel chain per parameter tensor)
  1 data on GPU   tokens generated on the GPU (no host work or copy in the step)
  2 AMP fp16      autocast + GradScaler: tensor cores
  3 fused AdamW   one fused optimiser kernel instead of per-tensor loops
  4 batch 32      bigger GEMMs, fewer launches per token
  5 compile       torch.compile: kernel fusion by the compiler
MFU = 6 N x tokens/s / peak, with --peak the GPU's MEASURED FP16 GEMM ceiling (scripts/ceilings.py).

    python learning/gpt/mfu_playbook.py --peak 17.7e12 --out results/learning/n5_mfu_laptop.csv
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critical_batch import GPT  # noqa: E402

VOCAB, CTX = 256, 256
STAGES = ["0 naive (fp32, CPU data, per-tensor AdamW)", "1 data on GPU", "2 AMP fp16", "3 fused AdamW",
          "4 batch 8 -> 32", "5 torch.compile"]


def run_stage(k, peak, steps, warmup):
    torch.manual_seed(0)
    model = GPT(VOCAB, CTX, d=512, layers=8, heads=8).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    amp, fused, batch = k >= 2, k >= 3, 32 if k >= 4 else 8
    opt = (torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True) if fused
           else torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False))
    step_model = torch.compile(model) if k >= 5 else model
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    times = []
    for s in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if k == 0:  # host-side data: numpy -> torch -> pageable copy, synchronous
            x = torch.from_numpy(rng.integers(0, VOCAB, (batch, CTX))).cuda()
        else:
            x = torch.randint(VOCAB, (batch, CTX), device="cuda", generator=g)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(step_model(x[:, :-1]).float().reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if s >= warmup:
            times.append(time.perf_counter() - t0)
    step_s = statistics.median(times)
    tok_s = batch * (CTX - 1) / step_s
    return {"stage": STAGES[k], "batch": batch, "step_ms": 1e3 * step_s, "tokens_per_s": tok_s,
            "model_TFLOPs": 6 * n_params * tok_s / 1e12, "MFU_pct": 100 * 6 * n_params * tok_s / peak,
            "params": n_params, "device": torch.cuda.get_device_name()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peak", type=float, required=True, help="measured FP16 GEMM ceiling, FLOP/s")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for k in range(len(STAGES)):
        rows.append(run_stage(k, a.peak, a.steps, a.warmup if k < 5 else a.warmup + 10))
        prev = rows[-2]["tokens_per_s"] if k else rows[-1]["tokens_per_s"]
        rows[-1]["gain_vs_previous"] = rows[-1]["tokens_per_s"] / prev
        print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rows[-1].items()}, flush=True)
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["stage", "step_ms", "tokens_per_s", "MFU_pct", "gain_vs_previous"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
