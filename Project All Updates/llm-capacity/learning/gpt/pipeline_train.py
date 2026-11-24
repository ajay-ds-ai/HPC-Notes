#!/usr/bin/env python3
"""N1a: pipeline parallelism by hand (GPipe schedule) and its bubble, course W1-2 Topic 4 / W9-10 Topic 5.

The 25.6M-parameter GPT (d = 512, 8 layers) is split into two stages of 4 layers: stage 0 holds the embeddings and
layers 0-3, stage 1 layers 4-7, the final norm and the head. A step of B sequences is cut into m micro-batches. GPipe
runs all m forwards (stage 0 sends each micro-batch's activations to stage 1), then all m backwards (stage 1 sends
each activation gradient back), then both stages take an optimiser step. The bubble model predicts a pipeline
efficiency E = m / (m + p - 1); measured E = T_single(m) / (p x T_pipe) uses a single GPU running the whole model on
the same m micro-batches (gradient accumulation), so the bubble is separated from small-micro-batch inefficiency.

    torchrun --nproc_per_node 2 learning/gpt/pipeline_train.py --mode pipe --micro 4 --out results/pipeline_t4.jsonl
    torchrun --nproc_per_node 1 learning/gpt/pipeline_train.py --mode single --micro 4 --out results/pipeline_t4.jsonl
On one GPU (smoke test) use --backend gloo: two ranks share the device and send through host memory.
fp32 throughout, so the two stages need no shared loss scale.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critical_batch import GPT  # noqa: E402

VOCAB = 256


class Stage0(nn.Module):
    def __init__(self, g: GPT):
        super().__init__()
        self.tok, self.pos, self.blocks = g.tok, g.pos, g.blocks[:4]

    def forward(self, idx):
        return self.blocks(self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device)))


class Stage1(nn.Module):
    def __init__(self, g: GPT):
        super().__init__()
        self.blocks, self.ln, self.head = g.blocks[4:], g.ln, g.head

    def forward(self, x):
        return self.head(self.ln(self.blocks(x)))


def send(t, dst, gloo):
    dist.send(t.detach().cpu() if gloo else t.detach().contiguous(), dst)


def recv(shape, src, gloo, dev):
    buf = torch.empty(shape, device="cpu" if gloo else dev)
    dist.recv(buf, src)
    return buf.to(dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["single", "pipe"], default="pipe")
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--backend", default="nccl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dist.init_process_group(a.backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    gloo = a.backend == "gloo"
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)) if not gloo else 0)
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    full = GPT(VOCAB, a.ctx, d=512, layers=8, heads=8)
    if a.mode == "single":
        model = full.to(dev)
    else:
        assert world == 2, "the pipeline has exactly two stages"
        model = (Stage0(full) if rank == 0 else Stage1(full)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    mb = a.batch // a.micro
    T = a.ctx - 1
    g = torch.Generator(device=dev).manual_seed(0)  # both stages draw the same tokens (stage 1 needs the targets)
    times, sent = [], 0
    for step in range(a.warmup + a.steps):
        data = torch.randint(VOCAB, (a.batch, a.ctx), device=dev, generator=g)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        if a.mode == "single":
            for i in range(a.micro):
                x = data[i * mb:(i + 1) * mb]
                loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, VOCAB), x[:, 1:].reshape(-1)) / a.micro
                loss.backward()
        elif rank == 0:
            outs = []
            for i in range(a.micro):  # all forwards
                y = model(data[i * mb:(i + 1) * mb, :-1])
                send(y, 1, gloo)
                outs.append(y)
                sent += y.numel() * 4
            for i in reversed(range(a.micro)):  # all backwards
                grad = recv(outs[i].shape, 1, gloo, dev)
                outs[i].backward(grad)
        else:
            ins, losses = [], []
            for i in range(a.micro):
                x = recv((mb, T, 512), 0, gloo, dev).requires_grad_(True)
                tgt = data[i * mb:(i + 1) * mb, 1:]
                losses.append(F.cross_entropy(model(x).reshape(-1, VOCAB), tgt.reshape(-1)) / a.micro)
                ins.append(x)
            for i in reversed(range(a.micro)):
                losses[i].backward()
                send(ins[i].grad, 0, gloo)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step >= a.warmup:
            times.append(time.perf_counter() - t0)
    step_s = statistics.median(times)
    # Correctness: the sum of all parameters after training must match between one GPU and the two stages
    # (same initialisation, same data; differences only from floating-point summation order).
    checksum = torch.tensor([sum(float(p.double().sum()) for p in model.parameters())], dtype=torch.float64,
                            device="cpu" if gloo else dev)
    if a.mode == "pipe":
        dist.all_reduce(checksum)
    if rank == 0:
        row = {"mode": a.mode, "gpus": world if a.mode == "pipe" else 1, "micro": a.micro, "micro_batch": mb,
               "batch": a.batch, "ctx": a.ctx, "step_s": step_s, "tokens_per_s": a.batch * T / step_s,
               "bubble_model_efficiency": a.micro / (a.micro + 1) if a.mode == "pipe" else None,
               "activation_MB_per_step_each_way": sent / max(1, a.warmup + a.steps) / 1e6 if a.mode == "pipe" else None,
               "param_checksum": float(checksum.item()), "backend": a.backend, "device": torch.cuda.get_device_name(dev)}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
