#!/usr/bin/env python3
"""M2 benchmark: Hugging Face's unfused RMSNorm and SiLU-mul vs kernels/fused_ops.py, alone and inside a decoder.

  micro    time per call for 1 .. 8,192 rows (decode .. prefill sizes) and GPU kernels per call (profiler)
  decoder  servers/graph_decoder.py on Qwen2.5-0.5B, eager and CUDA-graph replay, batch 1 and 16: ms per decode
           step and kernels per step, original vs fused; greedy tokens over 32 steps compared (fused vs original)

    python scripts/fusion_bench.py --out results/local_rtx3050ti/fusion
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
sys.path.insert(0, str(ROOT / "servers"))

from kernels.fused_ops import patch_qwen2, rmsnorm, silu_mul, unpatch_qwen2  # noqa: E402


def timed(fn, reps=30):
    for _ in range(5):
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


def kernels(fn) -> int:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def micro(rows):
    from transformers.models.qwen2 import modeling_qwen2 as mq
    norm = mq.Qwen2RMSNorm(896, eps=1e-6).cuda().half()
    silu = torch.nn.functional.silu
    for n in (1, 16, 256, 2048, 8192):
        x = torch.randn(n, 896, device="cuda").half()
        g, u = torch.randn(n, 4864, device="cuda").half(), torch.randn(n, 4864, device="cuda").half()
        cases = {("rmsnorm", "HF unfused"): lambda: norm(x),
                 ("rmsnorm", "fused"): lambda: rmsnorm(x, norm.weight, norm.variance_epsilon),
                 ("silu_mul", "HF unfused"): lambda: silu(g) * u,
                 ("silu_mul", "fused"): lambda: silu_mul(g, u)}
        for (op, impl), fn in cases.items():
            min_bytes = (2 * n * 896 * 2) if op == "rmsnorm" else (3 * n * 4864 * 2)
            ms = timed(fn)
            rows.append({"part": "micro", "op": op, "impl": impl, "rows": n, "ms": ms, "kernels": kernels(fn),
                         "GBps_of_min_bytes": min_bytes / ms / 1e6})
            print(rows[-1], flush=True)


def decoder(rows, model_id="Qwen/Qwen2.5-0.5B-Instruct", steps=32):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from graph_decoder import GraphDecoder
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    tokens = {}
    for fused in (False, True):
        patch_qwen2() if fused else unpatch_qwen2()
        for batch in (1, 16):
            enc = tok(["Explain why decode is memory-bound."] * batch, return_tensors="pt", padding=True).to("cuda")
            for capture in (False, True):
                dec = GraphDecoder(model, 512, buckets=(batch,), capture=capture, lengths=(512,))
                key, logits = dec.prefill(enc.input_ids, enc.attention_mask, needed_len=512)
                t = logits.argmax(-1)
                seq = []
                for _ in range(steps):  # greedy tokens, also the warm-up
                    t = dec.decode(key, t).argmax(-1)
                    seq.append(t[0].item())
                ms = timed(lambda: dec.decode(key, t), reps=20)
                k = kernels(lambda: dec.decode(key, t)) if not capture else float("nan")
                tokens[(fused, batch, capture)] = seq
                rows.append({"part": "decoder", "op": "decode step", "impl": "fused" if fused else "HF unfused",
                             "rows": batch, "mode": "graph" if capture else "eager", "ms": ms, "kernels": k})
                print(rows[-1], flush=True)
                del dec
                torch.cuda.empty_cache()
    unpatch_qwen2()
    for batch in (1, 16):
        a, b = tokens[(False, batch, True)], tokens[(True, batch, True)]
        rows.append({"part": "decoder", "op": "token agreement (graph)", "rows": batch,
                     "impl": "fused vs HF", "ms": float("nan"), "agree": sum(x == y for x, y in zip(a, b)) / len(a)})
        print(rows[-1], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    micro(rows)
    decoder(rows)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "fusion_bench.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
