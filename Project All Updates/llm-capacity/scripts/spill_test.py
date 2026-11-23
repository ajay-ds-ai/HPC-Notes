#!/usr/bin/env python3
"""Direct test of GPU memory spilling to host RAM (the laptop's serving collapse, JOURNAL 23 Nov).

On Windows/WSL the NVIDIA driver's "sysmem fallback" lets allocations exceed VRAM by backing them with
host memory; kernels that touch such buffers then run at PCIe speed instead of failing with out-of-memory.
This allocates tensors the size of vLLM's repetition-penalty bin counts ([256 x vocab] int64, 311 MB) far
past the card's capacity, then times the same element-wise kernel on a tensor in VRAM and on one allocated
after VRAM was full. On a GPU without fallback (Linux, or the policy set to "Prefer No Sysmem Fallback")
the allocation loop stops with out-of-memory instead.

    python scripts/spill_test.py --out results/local_rtx3050ti/spill_test.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def time_gt(x: torch.Tensor, reps: int = 10) -> float:
    for _ in range(2):
        x > 0
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        x > 0
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=151937)
    ap.add_argument("--max-blocks", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    free, total = torch.cuda.mem_get_info()
    n = a.rows * a.vocab
    first = torch.zeros(n, dtype=torch.long, device="cuda")
    res = {"device": torch.cuda.get_device_name(), "total_GiB": total / 2 ** 30, "free_at_start_GiB": free / 2 ** 30,
           "block_MB": n * 8 / 1e6, "gt_in_vram_ms": time_gt(first)}
    blocks, oom = [], None
    try:
        while len(blocks) < a.max_blocks:
            blocks.append(torch.zeros(n, dtype=torch.long, device="cuda"))
    except RuntimeError as e:  # out of memory: no fallback on this system
        oom = str(e)[:120]
    res["allocated_GiB"] = torch.cuda.memory_allocated() / 2 ** 30
    res["sysmem_fallback"] = res["allocated_GiB"] > res["total_GiB"]
    res["oom"] = oom
    if blocks:
        res["gt_beyond_vram_ms"] = time_gt(blocks[-1])
        res["slowdown"] = res["gt_beyond_vram_ms"] / res["gt_in_vram_ms"]
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
