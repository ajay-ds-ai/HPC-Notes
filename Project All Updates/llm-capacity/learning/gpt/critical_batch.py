#!/usr/bin/env python3
"""M11a: the critical batch size (course W12 §6.6, McCandlish et al. 2018) and 6ND / MFU (W12 Topic 1).

A small character-level GPT is trained on the course notes until its validation loss reaches a target, for a
sweep of batch sizes B (sequences of `ctx` characters), each at a few learning rates (keeping the fastest, since the
trade-off assumes a tuned optimiser per batch size). For every B it records S = optimiser steps and
E = S x B examples to reach the target, and the hardware efficiency of a step (MFU = 6 N x tokens/s over the
measured FP16 ceiling). Then it fits the steps/examples trade-off
        (S / Smin - 1) (E / Emin - 1) = 1,        B_crit = Emin / Smin
Below B_crit, doubling B halves the steps (examples are the same: perfect data parallelism). Above it, more
batch buys few fewer steps and wastes examples.

    python learning/gpt/critical_batch.py --out results/learning/m11a_critical_batch.csv
"""
from __future__ import annotations

import argparse
import glob
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import least_squares

NOTES = Path(__file__).resolve().parents[4]  # the HPC-Notes repository root


def corpus():
    files = sorted(glob.glob(str(NOTES / "HPC Combined Session _Weekly Notes" / "*.md")) +
                   glob.glob(str(NOTES / "Detailed notes" / "*.md")) + glob.glob(str(NOTES / "Common" / "*.md")))
    text = "".join(open(f, encoding="utf-8").read() for f in files)
    chars = sorted(set(text))
    idx = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([idx[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h = h

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, d=256, layers=4, heads=4):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.ln(self.blocks(x)))


def batch(data, b, ctx, gen):
    ix = torch.randint(len(data) - ctx - 1, (b,), generator=gen)
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x.cuda(non_blocking=True), y.cuda(non_blocking=True)


@torch.no_grad()
def val_loss(model, val, ctx, n_batches=8):
    gen = torch.Generator().manual_seed(1234)  # the same validation batches every time
    model.eval()
    losses = []
    for _ in range(n_batches):
        x, y = batch(val, 64, ctx, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            losses.append(F.cross_entropy(model(x).float().view(-1, model.head.out_features), y.view(-1)).item())
    model.train()
    return float(np.mean(losses))


def run(train, val, vocab, b, lr, ctx, target, max_examples, seed=0):
    torch.manual_seed(seed)
    model = GPT(vocab, ctx).cuda()
    n_params = sum(p.numel() for n_, p in model.named_parameters() if "pos" not in n_ and "tok" not in n_)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler()
    gen = torch.Generator().manual_seed(seed)
    eval_every = max(1, int(2048 / b))  # evaluate every ~2k sequences, whatever B is
    step, t_train, best = 0, 0.0, float("inf")
    while step * b < max_examples:
        x, y = batch(train, b, ctx, gen)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x).float().view(-1, vocab), y.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        step += 1
        if step % eval_every == 0:
            v = val_loss(model, val, ctx)
            best = min(best, v)
            if v <= target:
                break
    tokens_per_s = step * b * ctx / t_train
    return {"B": b, "lr": lr, "steps": step, "examples": step * b, "reached": best <= target, "best_val": best,
            "params_nonemb": n_params, "tokens_per_s": tokens_per_s,
            "mfu_pct_of_17.7TF": 100 * 6 * n_params * tokens_per_s / 17.7e12}


def fit(df):
    """Fit (S/Smin - 1)(E/Emin - 1) = 1 on the fastest run per B: S = Smin (1 + Bcrit / B)."""
    S, B = df.steps.to_numpy(float), df.B.to_numpy(float)
    r = least_squares(lambda p: np.log(p[0] * (1 + p[1] / B)) - np.log(S), [S.min() / 2, 32.0], bounds=([1, 1], [1e7, 1e5]))
    smin, bcrit = r.x
    return smin, bcrit, smin * bcrit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--target", type=float, default=2.0)
    ap.add_argument("--batches", default="4,8,16,32,64,128,256")
    ap.add_argument("--lr-mults", default="0.5,1,2")
    ap.add_argument("--max-examples", type=int, default=400000)
    a = ap.parse_args()
    train, val, vocab = corpus()
    print(f"corpus: {len(train) + len(val)} chars, vocab {vocab}", flush=True)
    rows = []
    for b in (int(x) for x in a.batches.split(",")):
        base = min(3e-3, 1e-3 * math.sqrt(b / 32))  # square-root learning-rate scaling as the starting guess
        for m in (float(x) for x in a.lr_mults.split(",")):
            r = run(train, val, vocab, b, base * m, a.ctx, a.target, a.max_examples)
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    best = df[df.reached].sort_values("steps").groupby("B", as_index=False).first().sort_values("B")
    smin, bcrit, emin = fit(best)
    print(best[["B", "lr", "steps", "examples", "best_val", "tokens_per_s", "mfu_pct_of_17.7TF"]].round(4).to_string(index=False))
    print(f"fit: Smin = {smin:.0f} steps, Emin = {emin:.0f} sequences, B_crit = {bcrit:.1f} sequences "
          f"({bcrit * a.ctx:.0f} tokens)")
    Path(a.out).with_name(Path(a.out).stem + "_fit.txt").write_text(
        f"Smin {smin:.1f}\nEmin {emin:.1f}\nBcrit_sequences {bcrit:.2f}\nBcrit_tokens {bcrit * a.ctx:.0f}\n")


if __name__ == "__main__":
    main()
