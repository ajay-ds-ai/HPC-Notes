#!/usr/bin/env python3
"""Quality guard for the quantisation ablation: a faster model that is wrong is not an improvement.

Two cheap, reproducible measures against a running OpenAI-compatible server:
  1. Perplexity of a fixed reference text (prompt log-probs via /v1/completions, echo=True).
  2. Greedy answers to fixed questions, compared with a reference run (exact match and token-level
     overlap), so drift is visible even when perplexity barely moves.

    python scripts/quality_check.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/quality_fp16.json
    python scripts/quality_check.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --reference results/quality_fp16.json \
        --out results/quality_awq.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import requests

REFERENCE_TEXT = (
    "High-performance computing is the practice of aggregating computing power to solve problems "
    "that are too large for a single machine. Modern supercomputers combine thousands of nodes, each "
    "with many CPU cores and accelerators, connected by a low-latency network. Performance depends "
    "not only on peak floating-point throughput but also on memory bandwidth, cache behaviour, and "
    "communication costs. The roofline model captures this by bounding attainable performance by the "
    "lesser of peak compute and the product of arithmetic intensity and memory bandwidth. Amdahl's "
    "law limits the speedup of a fixed workload by its serial fraction, while Gustafson's law observes "
    "that larger machines are usually used to solve larger problems. Profilers such as Nsight Systems "
    "reveal where time is spent, so that optimisation targets the true bottleneck rather than a guess."
)
QUESTIONS = [
    "What is 17 multiplied by 23? Answer with the number only.",
    "Name the capital of Australia in one word.",
    "Is 221 a prime number? Answer yes or no, then explain in one sentence.",
    "Translate 'good morning' into French.",
    "Give the chemical symbol for sodium.",
    "What does GPU stand for?",
    "Sort these numbers ascending: 42, 7, 19, 3.",
    "In one sentence, what is a KV cache in a transformer?",
    "If a train travels 120 km in 1.5 hours, what is its average speed in km/h?",
    "Complete the sequence: 2, 4, 8, 16, ...",
]


def perplexity(base: str, model: str, text: str) -> float:
    r = requests.post(f"{base}/v1/completions", json={"model": model, "prompt": text, "max_tokens": 1,
                                                      "echo": True, "logprobs": 0, "temperature": 0.0}, timeout=120)
    r.raise_for_status()
    lps = [x for x in r.json()["choices"][0]["logprobs"]["token_logprobs"] if x is not None]
    return math.exp(-sum(lps) / len(lps))


def answers(base: str, model: str) -> list[str]:
    out = []
    for q in QUESTIONS:
        r = requests.post(f"{base}/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": q}], "max_tokens": 64, "temperature": 0.0},
            timeout=120)
        r.raise_for_status()
        out.append(r.json()["choices"][0]["message"]["content"].strip())
    return out


def overlap(a: str, b: str) -> float:
    ta, tb = a.lower().split(), b.lower().split()
    if not ta and not tb:
        return 1.0
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    return 2 * common / (len(ta) + len(tb))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", help="JSON from a previous run (usually FP16) to compare against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"model": a.model, "perplexity": perplexity(a.base_url, a.model, REFERENCE_TEXT),
           "answers": answers(a.base_url, a.model)}
    if a.reference:
        ref = json.loads(Path(a.reference).read_text())
        res["vs_reference"] = {
            "reference_model": ref["model"],
            "perplexity_ratio": res["perplexity"] / ref["perplexity"],
            "exact_match": sum(x == y for x, y in zip(res["answers"], ref["answers"])) / len(QUESTIONS),
            "mean_token_overlap": sum(overlap(x, y) for x, y in zip(res["answers"], ref["answers"])) / len(QUESTIONS),
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "answers"}, indent=2))


if __name__ == "__main__":
    main()
