#!/usr/bin/env python3
"""Correctness of servers/continuous_batcher.py: sequences that join, leave and get compacted at
different times must produce exactly the tokens they would produce alone (plain greedy decoding).

Scenario: a small cache (L = 160) so compaction happens mid-flight; prompts of different lengths join at
different iterations; some finish early so their slots are reused by later arrivals. Run with and without CUDA
graphs, and with batch buckets (1, 2, 4), where early leavers also force sequences to move between slots.

    python scripts/continuous_batching_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "servers"))
sys.path.insert(0, str(ROOT / "scripts"))
from continuous_batcher import ContinuousBatcher  # noqa: E402
from graph_decode_check import reference_greedy  # noqa: E402

PROMPTS = ["Explain what a KV cache is.", "List three prime numbers and say why they are prime.",
           "What is the capital of France?", "Write a haiku about GPUs.", "Why is decode memory-bound?",
           "Define arithmetic intensity in one paragraph.", "Name a sorting algorithm and its complexity.",
           "What does HBM stand for, and why does it matter for GPUs?"]


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    enc = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True) for p in PROMPTS]
    enc = [e if isinstance(e, list) else e["input_ids"] for e in enc]
    budget = [40, 12, 60, 25, 100, 30, 50, 40]  # answers of different lengths: early leavers free slots
    arrive = [0, 0, 3, 5, 9, 14, 20, 26]  # iteration at which each request arrives

    for capture, buckets in ((False, None), (True, None), (False, (1, 2)), (True, (1, 2))):
        cb = ContinuousBatcher(model, slots=4, max_len=160, capture=capture, buckets=buckets)
        cb.reserve = 56
        pending = list(range(len(PROMPTS)))
        done, it, max_active = {}, 0, 0
        while pending or cb.active:
            for i in list(pending):
                if arrive[i] <= it and cb.can_admit(len(enc[i])):
                    seq, _ = cb.admit(i, enc[i])
                    pending.remove(i)
            for s in list(cb.active):
                if s.produced >= budget[s.job]:
                    done[s.job] = s.tokens[: budget[s.job]]
                    cb.retire(s)
            max_active = max(max_active, len(cb.active))
            if cb.active:
                cb.step()
            it += 1
        same = []
        for i, p in enumerate(PROMPTS):
            ids = torch.tensor([enc[i]], device="cuda")
            ref = reference_greedy(model, ids, torch.ones_like(ids), budget[i])[0].tolist()
            same.append(sum(a == b for a, b in zip(done[i], ref)) / budget[i])
        print(f"capture={capture} buckets={cb.buckets}: {cb.compactions} compactions, {cb.moves} slot moves, up to {max_active} concurrent; "
              f"tokens identical per request: {[round(100 * x) for x in same]}")
        assert all(x == 1.0 for x in same), "continuous batching changed the output"
        assert cb.compactions > 0, "scenario did not exercise compaction"
        assert len(cb.buckets) == 1 or cb.moves > 0, "scenario did not exercise slot moves"
    print("OK: every request decoded exactly as it would alone")


if __name__ == "__main__":
    main()
