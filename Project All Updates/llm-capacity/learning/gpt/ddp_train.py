#!/usr/bin/env python3
"""M11b / M12: data-parallel training on 2 x T4 over PCIe: DDP overlap, gradient buckets, accumulation, FSDP memory.

The GPT from critical_batch.py, scaled to d = 512, 8 layers (~25M parameters, so its 101 MB of fp32 gradients make
communication matter), trained on random tokens (only the speed and memory are measured). Launch with torchrun:

    torchrun --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 25 --out results/ddp_t4.jsonl
    torchrun --nproc_per_node 1 learning/gpt/ddp_train.py --mode single --out results/ddp_t4.jsonl

  --mode single | ddp | fsdp     one GPU / DistributedDataParallel / FullyShardedDataParallel (FULL_SHARD)
  --bucket-mb N                  DDP gradient bucket size: small = many all-reduces (latency), huge = one (no overlap)
  --accum K [--no-sync]          K micro-batches per optimiser step; --no-sync skips the all-reduce on the first K-1
Writes one JSON line per run: step time (median of timed steps), tokens/s, peak memory per GPU, and the measured
per-step communication model inputs. Per-GPU batch is fixed (weak scaling).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critical_batch import GPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["single", "ddp", "zero1", "fsdp"], default="ddp")
    ap.add_argument("--sharding", choices=["full", "grad_op"], default="full",
                    help="fsdp: full = ZeRO-3 (FULL_SHARD), grad_op = ZeRO-2 (SHARD_GRAD_OP)")
    ap.add_argument("--wrap", choices=["none", "block"], default="none",
                    help="fsdp: shard the whole model as one unit, or each transformer block separately")
    ap.add_argument("--bucket-mb", type=float, default=25)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--batch", type=int, default=16, help="sequences per GPU per micro-batch")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)
    vocab = 256
    model = GPT(vocab, a.ctx, d=512, layers=8, heads=8).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    if a.mode in ("ddp", "zero1"):
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, bucket_cap_mb=a.bucket_mb)
    elif a.mode == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy
        from critical_batch import Block
        model = FSDP(model, use_orig_params=True,
                     sharding_strategy=ShardingStrategy.FULL_SHARD if a.sharding == "full" else ShardingStrategy.SHARD_GRAD_OP,
                     auto_wrap_policy=ModuleWrapPolicy({Block}) if a.wrap == "block" else None)
    if a.mode == "zero1":  # ZeRO stage 1: each rank keeps the Adam state of half the parameters
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.AdamW, lr=3e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device="cuda").manual_seed(rank)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(a.warmup + a.steps):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for micro in range(a.accum):
            x = torch.randint(vocab, (a.batch, a.ctx), device="cuda", generator=g)
            last = micro == a.accum - 1
            ctx = model.no_sync() if (a.no_sync and not last and a.mode in ("ddp", "zero1")) else contextlib.nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(x[:, :-1]).float().reshape(-1, vocab), x[:, 1:].reshape(-1)) / a.accum
                scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step >= a.warmup:
            times.append(time.perf_counter() - t0)
    step_s = statistics.median(times)
    peak = torch.tensor([torch.cuda.max_memory_allocated() / 2 ** 20], device="cuda")
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        tokens = a.batch * (a.ctx - 1) * a.accum * world
        row = {"mode": a.mode, "gpus": world, "bucket_mb": a.bucket_mb if a.mode in ("ddp", "zero1") else None,
               "sharding": a.sharding if a.mode == "fsdp" else None, "wrap": a.wrap if a.mode == "fsdp" else None,
               "accum": a.accum,
               "no_sync": a.no_sync, "batch_per_gpu": a.batch, "ctx": a.ctx, "params": n_params,
               "grad_MB_fp32": n_params * 4 / 1e6, "step_s": step_s, "tokens_per_s": tokens / step_s,
               "peak_MiB_per_gpu": peak.item(), "device": torch.cuda.get_device_name()}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
