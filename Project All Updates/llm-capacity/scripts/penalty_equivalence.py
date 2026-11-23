#!/usr/bin/env python3
"""L1 end-to-end check: vLLM generates identical tokens with kernels/sparse_penalty.py as with its own dense
penalty code (repetition 1.1, frequency 0.2, presence 0.3; 32 prompts, 96 greedy tokens).

    python scripts/penalty_equivalence.py dense  /tmp/tok_dense.json
    python scripts/penalty_equivalence.py sparse /tmp/tok_sparse.json   # then compare the two JSON files
"""
import json, os, sys
from pathlib import Path
def main():
    sparse = sys.argv[1] == "sparse"
    if sparse:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import vllm.v1.sample.ops.penalties as vp
        from kernels.sparse_penalty import apply_penalties_sparse; vp.apply_penalties = apply_penalties_sparse
    from vllm import LLM, SamplingParams
    llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", dtype="half", max_model_len=2048, gpu_memory_utilization=0.8)
    sp = SamplingParams(max_tokens=96, temperature=0, repetition_penalty=1.1, frequency_penalty=0.2, presence_penalty=0.3)
    prompts = [f"Write a short story about the number {i}, repeating key words often." for i in range(32)]
    out = llm.generate(prompts, sp, use_tqdm=False)
    json.dump([o.outputs[0].token_ids for o in out], open(sys.argv[2], "w"))
if __name__ == "__main__":
    main()
