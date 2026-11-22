#!/usr/bin/env python3
"""Engine-free microbenchmarks of the two cost-model ingredients, timed with CUDA events.

  prefill: one forward pass over L prompt tokens (batch 1) for a sweep of L. Fits
           t(L) = a + max(c1 L, t_w) + c2 L^2 / 2, the prefill part of the simulator's iteration cost.
  decode : one decode step for B sequences that each hold ctx cached tokens, for a grid of (B, ctx).
           Compared against the roofline floor (weights + B ctx KV bytes) / DRAM bandwidth (H3).

    python scripts/microbench.py --model Qwen/Qwen2.5-0.5B-Instruct --gpu RTX3050TiLaptop \
        --out results/local_rtx3050ti/microbench_0.5B

These numbers are for Hugging Face eager mode (no CUDA graphs, no paged KV), so they include CPU
kernel-launch overhead that vLLM removes; the gap between the two is itself measured (E7).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench import specs  # noqa: E402


def cuda_time_ms(fn, iters: int, warmup: int = 3) -> tuple[float, float]:
    """Median and IQR of per-call GPU time over ``iters`` calls (each call timed separately)."""
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    q1, med, q3 = np.percentile(times, [25, 50, 75])
    return float(med), float(q3 - q1)


def prefill_sweep(model, lengths, iters):
    import torch
    rows = []
    for n in lengths:
        ids = torch.randint(100, 20000, (1, n), device="cuda")
        with torch.inference_mode():
            med, iqr = cuda_time_ms(lambda: model(ids, use_cache=False, logits_to_keep=1), iters)
        rows.append({"prompt_tokens": n, "ms": med, "iqr_ms": iqr})
        print(f"prefill L={n:5d}: {med:8.2f} ms (IQR {iqr:.2f})", flush=True)
    return pd.DataFrame(rows)


def gpu_busy_ms(fn, reps: int = 5) -> float:
    """Sum of CUDA kernel durations per call: the GPU's own work, without CPU launch gaps."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    total_us = sum((getattr(e, "self_device_time_total", 0) or 0) for e in prof.key_averages())
    return total_us / reps / 1e3


def decode_sweep(model, batches, contexts, iters, max_tokens):
    import torch
    rows = []
    import inspect
    cache_kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    for ctx in contexts:
        for b in batches:
            if b * ctx > max_tokens:
                continue
            ids = torch.randint(100, 20000, (b, ctx), device="cuda")
            with torch.inference_mode():
                out = model(ids, use_cache=True, logits_to_keep=1)
                cache = getattr(out, cache_kw)
                nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
                pos = torch.full((b, 1), ctx, device="cuda")

                # Time a decode step on a frozen cache: drop the appended token after each step so every
                # timed call sees exactly ctx cached tokens.
                def step(cache=cache):
                    model(nxt, position_ids=pos, use_cache=True, **{cache_kw: cache})
                    cache.crop(-1)

                med, iqr = cuda_time_ms(step, iters)
                busy = gpu_busy_ms(step)
            rows.append({"batch": b, "context": ctx, "ms": med, "iqr_ms": iqr, "gpu_busy_ms": busy})
            print(f"decode B={b:3d} ctx={ctx:5d}: wall {med:7.2f} ms (IQR {iqr:.2f})  GPU busy {busy:6.2f} ms", flush=True)
            del cache, out
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def fit_prefill(df: pd.DataFrame, tw_floor: float) -> dict:
    L = df.prompt_tokens.to_numpy(float)
    t = df.ms.to_numpy() / 1e3

    def resid(p):
        a, tw, c1, c2 = p
        return (a + np.maximum(c1 * L, tw) + c2 * L**2 / 2 - t) / t

    p0 = [1e-3, max(tw_floor, t.min() / 2), t.max() / L.max() / 2, 1e-8]
    r = least_squares(resid, p0, bounds=([0, tw_floor, 0, 0], [1, 1, 1, 1]))
    a, tw, c1, c2 = r.x
    return {"a_s": a, "t_w_s": tw, "c1_s_per_token": c1, "c2_s_per_token_ctx": c2,
            "rmse_rel": float(np.sqrt(np.mean(r.fun**2)))}


def fit_decode(df: pd.DataFrame, col: str = "ms") -> dict:
    """step = t0 + b1 * B * ctx + b0 * B (least squares, all terms >= 0)."""
    X = np.c_[np.ones(len(df)), df.batch * df.context, df.batch]
    y = df[col].to_numpy() / 1e3
    from scipy.optimize import nnls
    coef, _ = nnls(X / y[:, None], np.ones(len(y)))  # relative-error weighting
    pred = X @ coef
    return {"t0_s": coef[0], "b1_s_per_ctx_token": coef[1], "b0_s_per_seq": coef[2],
            "rmse_rel": float(np.sqrt(np.mean(((pred - y) / y) ** 2)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--gpu", default="RTX3050TiLaptop", choices=sorted(specs.GPUS))
    ap.add_argument("--lengths", default="64,128,256,512,768,1024,1536,2048")
    ap.add_argument("--batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--contexts", default="128,512,1024,2048")
    ap.add_argument("--max-batch-tokens", type=int, default=32768, help="skip (B, ctx) with B*ctx above this")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    m = specs.QWEN25[a.model]
    g = specs.GPUS[a.gpu]
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation=a.attn).cuda().eval()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "gpu_spec": a.gpu, "gpu_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "attn": a.attn, "weight_bytes": m.weight_bytes_read_per_decode_step(), "kv_bytes_per_token": m.kv_bytes_per_token()}

    pf = prefill_sweep(model, [int(x) for x in a.lengths.split(",")], a.iters)
    pf["roofline_ms"] = [1e3 * specs.prefill_floor_s(m, g, n) for n in pf.prompt_tokens]
    pf.to_csv(f"{out}_prefill.csv", index=False)

    dc = decode_sweep(model, [int(x) for x in a.batches.split(",")], [int(x) for x in a.contexts.split(",")],
                      a.iters, a.max_batch_tokens)
    dc["roofline_ms"] = [1e3 * specs.decode_step_floor_s(m, g, b, c) for b, c in zip(dc.batch, dc.context)]
    dc["pct_of_roofline"] = 100 * dc.roofline_ms / dc.ms
    dc["busy_pct_of_roofline"] = 100 * dc.roofline_ms / dc.gpu_busy_ms
    dc.to_csv(f"{out}_decode.csv", index=False)

    tw_floor = m.weight_bytes_read_per_decode_step() / g.mem_bw_bytes
    fits = {"prefill": fit_prefill(pf, tw_floor), "decode_wall": fit_decode(dc, "ms"),
            "decode": fit_decode(dc, "gpu_busy_ms"), "meta": meta}
    fp, fd = fits["prefill"], fits["decode"]
    fits["interpretation"] = {
        "linear_layers_TFLOPs": 2 * m.params_non_embedding / fp["c1_s_per_token"] / 1e12 if fp["c1_s_per_token"] else None,
        "pct_of_peak_flops": 100 * 2 * m.params_non_embedding / fp["c1_s_per_token"] / g.peak_fp16_tensor_flops if fp["c1_s_per_token"] else None,
        "decode_floor_ms_gpu_busy_vs_wall_vs_roofline": [1e3 * fd["t0_s"], 1e3 * fits["decode_wall"]["t0_s"], 1e3 * tw_floor],
        "kv_read_GBps_effective": m.kv_bytes_per_token() / fd["b1_s_per_ctx_token"] / 1e9 if fd["b1_s_per_ctx_token"] else None,
    }
    Path(f"{out}_fit.json").write_text(json.dumps(fits, indent=2))
    print(json.dumps({k: fits[k] for k in ("prefill", "decode_wall", "decode", "interpretation")}, indent=2))


if __name__ == "__main__":
    main()
