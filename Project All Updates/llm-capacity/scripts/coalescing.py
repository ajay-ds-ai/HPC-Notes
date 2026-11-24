#!/usr/bin/env python3
"""M1: memory coalescing and KV-cache layout, measured with Triton kernels (course W1-2 SIMT/warps; W3-4 AoS/SoA).

  stride  each program reads BLOCK fp32 elements at addresses base + i * s and sums them. Useful bandwidth =
          4 bytes x elements / time. DRAM is read in 32-byte sectors, so the expectation is
          BW(s) ~= BW(1) / min(s, 8): every extra stride step wastes more of each sector until one element per sector.
  paged   decode-style read of a paged KV cache: N sequences x T tokens x H kv heads x D dims (fp16), stored in
          physical blocks of B tokens placed at random (as vLLM's block table does); one program per logical
          block gathers it and reduces it. Bandwidth vs block size B. Also reports the memory a sequence wastes
          on its partly filled last block (B/2 tokens on average): the real reason block size is a trade-off.

    python scripts/coalescing.py --out results/local_rtx3050ti/coalescing.csv
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import pandas as pd
import torch
import triton
import triton.language as tl


@triton.jit
def strided_sum(x_ptr, out_ptr, n, stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(x_ptr + i.to(tl.int64) * stride, mask=m, other=0.0)
    tl.store(out_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def paged_sum(kv_ptr, table_ptr, out_ptr, blocks_per_seq, B: tl.constexpr, HD: tl.constexpr):
    # program = (sequence, logical block); a physical block holds B tokens x HD contiguous elements
    seq = tl.program_id(0)
    lb = tl.program_id(1)
    phys = tl.load(table_ptr + seq * blocks_per_seq + lb).to(tl.int64)
    offs = tl.arange(0, B)[:, None] * HD + tl.arange(0, HD)[None, :]
    v = tl.load(kv_ptr + phys * (B * HD) + offs).to(tl.float32)
    tl.store(out_ptr + seq * blocks_per_seq + lb, tl.sum(tl.sum(v, axis=1), axis=0))


def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16 * 2 ** 20, help="elements read per stride test (fp32)")
    a = ap.parse_args()
    rows = []
    BLOCK = 1024
    for s in (1, 2, 4, 8, 16, 32, 64):
        # Keep the array <= 1 GiB: a first run read 4 GB at stride 64 on the 4 GB laptop GPU, which spilled to host
        # memory (WSL sysmem fallback) and measured PCIe, not coalescing.
        n = min(a.n, 2 ** 28 // s)
        x = torch.ones(n * s, device="cuda", dtype=torch.float32)
        out = torch.empty(triton.cdiv(n, BLOCK), device="cuda")
        ms = timed(lambda: strided_sum[(triton.cdiv(n, BLOCK),)](x, out, n, s, BLOCK=BLOCK))
        rows.append({"test": "stride", "param": s, "elements": n, "ms": ms, "useful_GBps": n * 4 / ms / 1e6})
        print(rows[-1], flush=True)
        del x
        torch.cuda.empty_cache()
    # Paged KV: Qwen2.5-0.5B shape per layer: 2 kv heads x 64 dims; 256 sequences x 1,024 tokens.
    N, T, HD = 256, 1024, 2 * 64
    for B in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        bps = T // B
        nblocks = N * bps
        kv = torch.randn(nblocks * B * HD, device="cuda", dtype=torch.float16)
        table = torch.randperm(nblocks, device="cuda", dtype=torch.int32).reshape(N, bps).contiguous()
        out = torch.empty(N * bps, device="cuda")
        ms = timed(lambda: paged_sum[(N, bps)](kv, table, out, bps, B=B, HD=HD))
        rows.append({"test": "paged", "param": B, "ms": ms, "useful_GBps": kv.numel() * 2 / ms / 1e6,
                     "contiguous_bytes": B * HD * 2, "avg_waste_tokens_per_seq": (B - 1) / 2})
        print(rows[-1], flush=True)
        del kv
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    base = df[(df.test == "stride") & (df.param == 1)].useful_GBps.iloc[0]
    df["pred_GBps"] = df.apply(lambda r: base / min(r.param, 8) if r.test == "stride" else float("nan"), axis=1)
    df["device"] = torch.cuda.get_device_name()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
