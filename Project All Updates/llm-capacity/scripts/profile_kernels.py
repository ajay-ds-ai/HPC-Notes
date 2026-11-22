#!/usr/bin/env python3
"""Kernel-level time breakdown, to test hypothesis H2 (attention, not GEMM, dominates long prefill).

Two independent routes, so the conclusion does not rest on one tool:

  A. Standalone microbenchmark (no vLLM): one HF forward pass per prompt length under
     torch.profiler; CUDA kernel time is grouped into GEMM / attention / norm+activation / other.
         python scripts/profile_kernels.py micro --model Qwen/Qwen2.5-1.5B-Instruct --lengths 256,512,1024,1536,2000

  B. A vLLM server trace. Start the server with the torch profiler enabled (vLLM 0.33: env
     VLLM_TORCH_PROFILER_DIR=/kaggle/working/prof), POST /start_profile, run a short load, POST
     /stop_profile, then summarise the Chrome trace it wrote:
         python scripts/profile_kernels.py trace /kaggle/working/prof/*.pt.trace.json.gz

Both print and save a CSV of kernel-time share by category.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

# Kernel-name patterns. Order matters: first match wins.
CATEGORIES = [
    ("attention", re.compile(r"attn|attention|flash|fmha|softmax|_fwd_kernel|unified_attention|paged|"
                             r"reshape_and_cache|rotary|efficient_attention", re.I)),
    ("gemm", re.compile(r"gemm|xmma|cutlass|cublas|matmul|s1688|s16816|h1688|wmma|sm75_|ampere_", re.I)),
    ("norm/activation", re.compile(r"rms|norm|silu|gelu|act_and_mul|mul_kernel", re.I)),
    ("sampling/logits", re.compile(r"argmax|topk|sort|sampl|log_softmax|cross_entropy", re.I)),
    ("memory/copy", re.compile(r"memcpy|memset|copy|cat|index|gather|scatter|fill", re.I)),
]


def categorise(name: str) -> str:
    for cat, pat in CATEGORIES:
        if pat.search(name):
            return cat
    return "other"


def summarise(kernels: dict[str, float]) -> pd.DataFrame:
    by = defaultdict(float)
    for name, us in kernels.items():
        by[categorise(name)] += us
    total = sum(by.values())
    df = pd.DataFrame([{"category": k, "gpu_ms": v / 1e3, "share_pct": 100 * v / total} for k, v in by.items()])
    return df.sort_values("gpu_ms", ascending=False)


def from_trace(path: Path) -> dict[str, float]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        trace = json.load(fh)
    kernels = defaultdict(float)
    for ev in trace.get("traceEvents", []):
        if ev.get("cat") in ("kernel", "Kernel") and "dur" in ev:
            kernels[ev["name"]] += float(ev["dur"])  # microseconds
    return kernels


def micro(args):
    import contextlib

    import torch
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
                                                 attn_implementation=args.attn).cuda().eval()
    # With attn=sdpa, PyTorch picks a kernel per GPU: FlashAttention needs sm_80+, so a T4 gets the
    # memory-efficient kernel and an Ampere laptop gets FlashAttention. Forcing the backend makes the
    # comparison explicit on one GPU.
    backend = contextlib.nullcontext  # a factory: context managers from sdpa_kernel are single-use
    if args.sdpa_backend != "auto":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        choice = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                  "math": SDPBackend.MATH}[args.sdpa_backend]
        backend = lambda: sdpa_kernel(choice)  # noqa: E731
    print(f"GPU {torch.cuda.get_device_name(0)} (sm_{''.join(map(str, torch.cuda.get_device_capability()))}), "
          f"attn={args.attn}, sdpa backend={args.sdpa_backend}")
    rows = []
    for n in (int(x) for x in args.lengths.split(",")):
        ids = torch.randint(100, 20000, (1, n), device="cuda")
        with torch.inference_mode(), backend():
            for _ in range(3):  # warm-up: cuBLAS heuristics, allocator
                model(ids)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                model(ids)
            end.record()
            torch.cuda.synchronize()
            wall_ms = start.elapsed_time(end) / args.iters
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                model(ids)
                torch.cuda.synchronize()
        kernels = defaultdict(float)
        sdpa_us = 0.0
        for evt in prof.key_averages():
            self_us = getattr(evt, "self_device_time_total", 0) or 0
            if self_us and "aten::" not in evt.key:
                kernels[evt.key] += self_us
            if evt.key == "aten::scaled_dot_product_attention":
                # Inclusive device time of the attention op, whatever kernels it launched: this also
                # counts the plain GEMMs of the math backend, which name-based matching cannot.
                sdpa_us += getattr(evt, "device_time_total", 0) or 0
        if not kernels:
            print(f"L={n:5d}  profiler captured no kernels; skipped")
            continue
        s = summarise(kernels)
        total_us = sum(kernels.values())
        op_share = 100 * sdpa_us / total_us if total_us else float("nan")
        for _, r in s.iterrows():
            rows.append({"gpu": torch.cuda.get_device_name(0), "attn": args.attn, "sdpa_backend": args.sdpa_backend,
                         "prompt_tokens": n, "forward_ms": wall_ms, "attention_op_share_pct": op_share, **r.to_dict()})
        attn = s.loc[s.category == "attention", "share_pct"].sum()
        print(f"L={n:5d}  forward {wall_ms:7.1f} ms   attention kernels {attn:5.1f}%   "
              f"attention op (inclusive) {op_share:5.1f}% of GPU time")
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"saved {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("micro")
    m.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    m.add_argument("--lengths", default="256,512,1024,1536,2000")
    m.add_argument("--attn", default="sdpa", help="eager | sdpa | flash_attention_2 (sm_80+ only)")
    m.add_argument("--sdpa-backend", choices=["auto", "flash", "efficient", "math"], default="auto")
    m.add_argument("--iters", type=int, default=10)
    m.add_argument("--out", default="results/profile_micro.csv")
    t = sub.add_parser("trace")
    t.add_argument("paths", nargs="+")
    t.add_argument("--out", default="results/profile_trace.csv")
    args = ap.parse_args()
    if args.cmd == "micro":
        micro(args)
        return
    kernels = defaultdict(float)
    for p in args.paths:
        for k, v in from_trace(Path(p)).items():
            kernels[k] += v
    if not kernels:
        sys.exit("no CUDA kernel events found in the trace(s)")
    s = summarise(kernels)
    print(s.round(2).to_string(index=False))
    top = sorted(kernels.items(), key=lambda kv: -kv[1])[:15]
    print("\nTop kernels:")
    for name, us in top:
        print(f"  {us / 1e3:9.2f} ms  [{categorise(name)}]  {name[:110]}")
    s.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
