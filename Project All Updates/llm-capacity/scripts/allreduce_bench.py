#!/usr/bin/env python3
"""G4: measure the inter-GPU link the way the course models it (Hockney alpha-beta, ring all-reduce).

Times NCCL all-reduce of FP16 buffers from 2 KiB to 64 MiB on every visible GPU (one process per GPU,
torch.distributed), median of repeats with CUDA events after warm-up, then fits the ring model

    t(n) = 2(p-1) * alpha + 2(p-1)/p * n / beta

by least squares: alpha = per-step latency, beta = bus bandwidth (bytes/s). The sizes include what tensor
parallelism actually sends for Qwen2.5-1.5B: d_model x 2 bytes per token per all-reduce, i.e. 3 KiB per
decode token and ~4.6 MiB for a 1,500-token prefill chunk. Also records whether the GPUs can reach each
other peer-to-peer (otherwise NCCL stages through host memory).

    python scripts/allreduce_bench.py --out results/allreduce_t4.csv     # fit -> results/allreduce_t4_fit.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES = [2 ** k for k in range(11, 27)]  # 2 KiB .. 64 MiB


def worker(rank: int, world: int, port: int, out: str, reps: int):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    rows = []
    for nbytes in SIZES:
        x = torch.ones(nbytes // 2, device="cuda", dtype=torch.float16)
        for _ in range(5):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            dist.all_reduce(x)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) / 1e3)
        t = statistics.median(times)
        rows.append({"bytes": nbytes, "time_s": t, "algbw_GBps": nbytes / t / 1e9,
                     "busbw_GBps": nbytes / t / 1e9 * 2 * (world - 1) / world})
    if rank == 0:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    dist.destroy_process_group()


def fit(csv_path: str, world: int) -> dict:
    rows = list(csv.DictReader(open(csv_path)))
    n = np.array([float(r["bytes"]) for r in rows])
    t = np.array([float(r["time_s"]) for r in rows])
    steps = 2 * (world - 1)
    # t = steps*alpha + (steps/world) * n / beta  ->  linear in (alpha, 1/beta); weight by 1/t (relative error)
    A = np.stack([np.full_like(n, steps), steps / world * n], axis=1) / t[:, None]
    (alpha, inv_beta), *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    pred = steps * alpha + steps / world * n * inv_beta
    return {"world": world, "alpha_s": float(alpha), "beta_Bps": float(1 / inv_beta),
            "median_abs_pct_err": float(np.median(np.abs(pred / t - 1)) * 100)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--port", type=int, default=29511)
    a = ap.parse_args()
    world = torch.cuda.device_count()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(world, a.port, a.out, a.reps), nprocs=world, join=True)
    if world < 2:
        print("one GPU: an all-reduce moves no data; timings are launch latency only (smoke test)")
        return
    f = fit(a.out, world)
    f["peer_access"] = [[torch.cuda.can_device_access_peer(i, j) if i != j else True for j in range(world)]
                        for i in range(world)]
    f["device"], f["nccl"] = torch.cuda.get_device_name(0), ".".join(map(str, torch.cuda.nccl.version()))
    Path(a.out).with_name(Path(a.out).stem + "_fit.json").write_text(json.dumps(f, indent=2))
    print(json.dumps(f, indent=2))


if __name__ == "__main__":
    main()
