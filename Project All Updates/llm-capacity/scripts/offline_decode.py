#!/usr/bin/env python3
"""F1 diagnosis: decode throughput of the bare vLLM engine (no HTTP server, no load generator).

Same model, dtype and memory setting as the served runs; fixed 136-token greedy answers to short
chat-like prompts, one batch at a time. If this is much faster than the served run at the same
number of running requests, the serving frontend (API server + client on the same CPU) is the limit,
not the GPU.

    python scripts/offline_decode.py --out results/local_rtx3050ti/offline_decode.csv
"""
from __future__ import annotations

import argparse
import csv
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batches", default="16,64,128,256")
    ap.add_argument("--output-tokens", type=int, default=136)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="1.1 = what vLLM inherits for Qwen from generation_config.json when serving")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(a.model, dtype="half", max_model_len=2048, gpu_memory_utilization=a.gpu_memory_utilization)
    sp = SamplingParams(max_tokens=a.output_tokens, temperature=0, ignore_eos=True,
                        repetition_penalty=a.repetition_penalty)
    rows = []
    for n in (int(x) for x in a.batches.split(",")):
        prompts = [f"Request {i}: explain one fact about the number {i} in detail." for i in range(n)]
        llm.generate(prompts[:4], sp, use_tqdm=False)
        t = time.perf_counter()
        out = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        tok = sum(len(o.outputs[0].token_ids) for o in out)
        rows.append({"batch": n, "repetition_penalty": a.repetition_penalty, "tokens_per_s": round(tok / dt), "step_ms": round(1e3 * dt / a.output_tokens, 1)})
        print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
