#!/usr/bin/env python3
"""L1 benchmark: vLLM's dense penalties vs our sparse fused kernel (kernels/sparse_penalty.py).

For each batch size n: random FP32 logits [n x vocab], 60 prompt tokens and up to 256 output tokens per row
(drawn from a small id range so tokens repeat, some rows padded), repetition 1.1 plus non-zero frequency and
presence penalties so every term is exercised. Checks the two results agree, then times each (CUDA events,
median) and records the extra GPU memory each allocates (peak minus resident).

    python scripts/penalty_bench.py --out results/local_rtx3050ti/penalty_bench.csv
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernels.sparse_penalty import apply_penalties_sparse  # noqa: E402


def make_inputs(n, vocab, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(n, vocab, device="cuda", generator=g) * 4
    prompt = torch.randint(0, 5000, (n, 60), device="cuda", generator=g)
    out = torch.randint(0, 3000, (n, 256), device="cuda", generator=g)
    lens = torch.randint(1, 257, (n,), device="cuda", generator=g)
    out[torch.arange(256, device="cuda")[None, :] >= lens[:, None]] = vocab  # pad: answers of different lengths
    pen = lambda v: torch.full((n,), v, device="cuda")  # noqa: E731
    return logits, prompt, out, pen(0.3), pen(0.2), pen(1.1)


def timed(fn, reps=10):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def extra_mem_mb(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--batches", default="16,64,128,256,512")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm.model_executor.layers.utils import apply_penalties as dense
    rows = []
    for n in (int(x) for x in a.batches.split(",")):
        logits, prompt, out, pres, freq, rep = make_inputs(n, a.vocab)
        ref = dense(logits.clone(), prompt, out, pres, freq, rep)
        ours = apply_penalties_sparse(logits.clone(), prompt, out, pres, freq, rep)
        diff = (ref - ours).abs().max().item()
        changed = (ref != logits).sum().item()
        work = {"vLLM dense": lambda: dense(logits.clone(), prompt, out, pres, freq, rep),
                "sparse fused (ours)": lambda: apply_penalties_sparse(logits.clone(), prompt, out, pres, freq, rep)}
        clone_ms = timed(lambda: logits.clone())
        for name, fn in work.items():
            fn()
            rows.append({"batch": n, "impl": name, "ms": round(timed(fn) - clone_ms, 3),
                         "extra_MB": round(extra_mem_mb(fn) - n * a.vocab * 4 / 1e6, 1),
                         "max_abs_diff_vs_vllm": diff, "logits_changed": changed})
        print(rows[-2], rows[-1], sep="\n", flush=True)
        del logits, prompt, out, ref, ours
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.pivot(index="batch", columns="impl", values=["ms", "extra_MB"]).to_string())


if __name__ == "__main__":
    main()
