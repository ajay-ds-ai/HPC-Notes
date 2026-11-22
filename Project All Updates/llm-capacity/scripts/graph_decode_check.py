#!/usr/bin/env python3
"""Correctness and speed of servers/graph_decoder.py against eager decoding.

Correctness: greedy tokens from the graph decoder must equal (a) the same decoder run eagerly and
(b) an independent reference: plain greedy decoding with Transformers' default dynamic cache, one
prompt at a time. (Do not use model.generate() as the reference: it applies the model's generation
config, e.g. Qwen2.5's repetition_penalty=1.1, even with do_sample=False.)
Speed: per-step wall time (CUDA events) for each batch bucket, eager vs graph replay.

    python scripts/graph_decode_check.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/local_rtx3050ti/graph_decode.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "servers"))
from graph_decoder import GraphDecoder  # noqa: E402

PROMPTS = ["Explain what a KV cache is.", "List three prime numbers.", "What is the capital of France?",
           "Write a haiku about GPUs.", "Why is decode memory-bound?", "Define arithmetic intensity.",
           "Name a sorting algorithm.", "What does HBM stand for?"]


def left_pad(tok, texts):
    tok.padding_side = "left"
    enc = tok([tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
               for t in texts], return_tensors="pt", padding=True)
    return enc["input_ids"].cuda(), enc["attention_mask"].cuda()


def run(dec: GraphDecoder, ids, mask, steps):
    b, logits = dec.prefill(ids, mask, needed_len=ids.shape[1] + steps)
    toks = [logits.argmax(-1)]
    for _ in range(steps - 1):
        toks.append(dec.decode(b, toks[-1]).argmax(-1))
    return torch.stack(toks, 1), b


@torch.inference_mode()
def reference_greedy(model, ids, mask, steps):
    """Plain greedy decoding with the default dynamic KV cache: the independent reference."""
    out = model(input_ids=ids, attention_mask=mask, use_cache=True)
    key = "cache" if hasattr(out, "cache") else "past_key_values"
    cache, am = getattr(out, key), mask.clone()
    toks = [out.logits[:, -1].argmax(-1)]
    for _ in range(steps - 1):
        am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
        o = model(input_ids=toks[-1][:, None], attention_mask=am, use_cache=True, **{key: cache})
        cache = getattr(o, key)
        toks.append(o.logits[:, -1].argmax(-1))
    return torch.stack(toks, 1)


def time_steps(dec: GraphDecoder, ids, mask, steps, needed_len=None):
    b, logits = dec.prefill(ids, mask, needed_len=needed_len)
    t = logits.argmax(-1)
    for _ in range(3):
        t = dec.decode(b, t).argmax(-1)
    torch.cuda.synchronize()
    times = []
    for _ in range(steps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        t = dec.decode(b, t).argmax(-1)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))


def time_dynamic(model, ids, mask, steps):
    """Per-step time of plain eager decoding with the default dynamic cache (the HF server without graphs)."""
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask, use_cache=True)
        key = "cache" if hasattr(out, "cache") else "past_key_values"
        cache, am, t = getattr(out, key), mask.clone(), out.logits[:, -1].argmax(-1)
        times = []
        for i in range(steps + 3):
            am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            o = model(input_ids=t[:, None], attention_mask=am, use_cache=True, **{key: cache})
            e.record()
            torch.cuda.synchronize()
            cache, t = getattr(o, key), o.logits[:, -1].argmax(-1)
            if i >= 3:
                times.append(s.elapsed_time(e))
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    buckets = (1, 2, 4, 8, 16)
    eager = GraphDecoder(model, a.max_len, buckets=buckets, capture=False, lengths=(512,))
    graph = GraphDecoder(model, a.max_len, buckets=buckets, capture=True, lengths=(512, 1024))

    ids, mask = left_pad(tok, PROMPTS[:5])  # 5 rows -> bucket 8, exercises row padding
    te, _ = run(eager, ids, mask, 24)
    tg, b = run(graph, ids, mask, 24)
    same = (te == tg).float().mean().item()
    print(f"graph vs same decoder eager: {100 * same:.1f}% of greedy tokens identical (bucket {b}, 5 real rows)")
    ref = torch.cat([reference_greedy(model, *left_pad(tok, [p]), 24) for p in PROMPTS[:5]])
    same_ref = (ref == tg).float().mean().item()
    print(f"graph vs independent greedy reference (dynamic cache, unpadded): {100 * same_ref:.1f}% identical")
    same = min(same, same_ref)
    print("sample:", tok.decode(tg[0], skip_special_tokens=True)[:80].replace("\n", " "))

    rows = []
    for n in (1, 2, 4, 8, 16):
        ids, mask = left_pad(tok, (PROMPTS * 2)[:n])
        need = ids.shape[1] + a.steps + 8
        d_ms = time_dynamic(model, ids, mask, a.steps)
        g_full = time_steps(graph, ids, mask, a.steps, needed_len=a.max_len)
        g_fit = time_steps(graph, ids, mask, a.steps, needed_len=need)
        rows.append({"batch": n, "eager_dynamic_ms": d_ms, "graph_full_cache_ms": g_full, "graph_fitted_cache_ms": g_fit,
                     "speedup_full": d_ms / g_full, "speedup_fitted": d_ms / g_fit,
                     "fitted_cache_len": graph.length_for(need), "full_cache_len": a.max_len})
        print(f"B={n:2d}: eager {d_ms:6.2f}  graph+{a.max_len}-cache {g_full:6.2f}  graph+{graph.length_for(need)}-cache "
              f"{g_fit:6.2f} ms/step   ({d_ms / g_full:3.1f}x, {d_ms / g_fit:3.1f}x)")
    df = pd.DataFrame(rows)
    df["tokens_identical_pct"] = 100 * same
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
