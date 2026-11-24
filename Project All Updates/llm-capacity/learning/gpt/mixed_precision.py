#!/usr/bin/env python3
"""N2: mixed-precision numerics on the course-notes GPT (DRAM / FP / BF notes).

Same seed, data and learning rate; only the number format changes:
  fp32             everything in fp32
  fp16 no scaler   autocast fp16 forward/backward, fp32 weights, no loss scaling
  fp16 + scaler    autocast fp16 with dynamic loss scaling (GradScaler)
  bf16             autocast bf16 (fp32's exponent range, 8-bit mantissa; Ampere and newer)
  pure fp16        weights, gradients and Adam state all fp16, no fp32 master copy (eps 1e-4, representable)
  pure fp16 eps1e-8  the same with Adam's default eps = 1e-8, which is below fp16's smallest subnormal (6e-8)
Per run: validation loss every 100 steps, tokens/s, and the share of parameter-gradient values that are exactly zero.
For the fp32 run it also reports the share of gradient values that fp16 could not hold: below 6e-8 (flush to zero)
and below 6.1e-5 (subnormal, reduced precision).

    python learning/gpt/mixed_precision.py --out results/learning/n2_mixed_precision.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critical_batch import GPT, batch, corpus, val_loss  # noqa: E402

MODES = ["fp32", "fp16 no scaler", "fp16 + scaler", "bf16", "pure fp16", "pure fp16 eps1e-8"]


def train(mode, train_data, val, vocab, steps, b=32, ctx=128, lr=2e-3):
    torch.manual_seed(0)
    model = GPT(vocab, ctx).cuda()
    pure = mode.startswith("pure")
    if pure:
        model = model.half()
    eps = 1e-8 if (not pure or mode.endswith("eps1e-8")) else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, eps=eps)
    amp_dtype = {"fp16 no scaler": torch.float16, "fp16 + scaler": torch.float16, "bf16": torch.bfloat16}.get(mode)
    scaler = torch.amp.GradScaler(enabled=mode == "fp16 + scaler")
    gen = torch.Generator().manual_seed(0)
    curve, zero_frac, under, t_train = [], [], [], 0.0
    for step in range(1, steps + 1):
        x, y = batch(train_data, b, ctx, gen)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss = F.cross_entropy(model(x).float().view(-1, vocab), y.view(-1))
        scaler.scale(loss).backward()
        if step % 100 == 0:
            g = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None])
            if scaler.is_enabled():
                g = g / scaler.get_scale()
            zero_frac.append(float((g == 0).float().mean()))
            if mode == "fp32":
                under.append((float((g.abs() < 6e-8).float().mean()), float((g.abs() < 6.1e-5).float().mean())))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        if step % 100 == 0:
            if pure:  # evaluate the fp16 model in fp16
                with torch.no_grad():
                    v = val_loss(model, val, ctx)
            else:
                v = val_loss(model, val, ctx)
            curve.append(v)
    row = {"mode": mode, "steps": steps, "final_val_loss": curve[-1], "min_val_loss": min(curve),
           "tokens_per_s": steps * b * ctx / t_train, "zero_grad_frac_mean": sum(zero_frac) / len(zero_frac),
           **{f"val@{100 * (i + 1)}": v for i, v in enumerate(curve)}}
    if under:
        row["fp32_grads_below_fp16_min_subnormal"] = sum(u[0] for u in under) / len(under)
        row["fp32_grads_below_fp16_min_normal"] = sum(u[1] for u in under) / len(under)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train_data, val, vocab = corpus()
    rows = []
    for m in MODES:
        r = train(m, train_data, val, vocab, a.steps)
        rows.append(r)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["mode", "final_val_loss", "min_val_loss", "tokens_per_s", "zero_grad_frac_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
