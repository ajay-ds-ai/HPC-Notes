---

## title: HPC Capstone - Study Topics Before Starting  
tags: [hpc-capstone, llm-serving, study-plan, learning]  
created: 2026-11-22  
status: active  
related: ["[[HPC Capstone]]", "[[Updated Plan of Action]]", "[[Smoke Test Results]]", "[[SLO Profiles]]", "[[Capacity Calculator]]", "[[Experiment Journal]]"]

# Topics to learn before starting

> [!summary] How to use this  
> Learn just enough to run the next experiment, then let the experiments teach the rest. Total prep time is about **8-10 hours per person** for Tier 1, and the other tiers happen alongside the work. Each topic ends with a self-check you should be able to answer.

## Tier 1: before the next session (about 8-10 hours)

|#|Topic|Time|Why it matters|
|---|---|---|---|
|1|**Prefill vs decode, ISL and OSL**|1 h|The TA's main tool for finding where time goes|
|2|**Metrics and SLOs:** TTFT, ITL, end-to-end latency, throughput, goodput, percentiles|1.5 h|Your whole objective is built on these|
|3|**KV-cache memory and sizing**|2 h|The TA named it as the core formula|
|4|**How vLLM works:** continuous batching, PagedAttention, prefix caching, chunked prefill|2 h|You'll tune these settings|
|5|**Load-testing basics:** closed vs open loop, concurrency vs request rate, warm-up|1.5 h|Prevents the mistakes we already made|

### 1. Prefill vs decode, ISL and OSL

- **Prefill** reads the whole prompt in one big parallel pass. **Decode** writes one token at a time.
- A high ISL:OSL ratio with no cache hits means prefill dominates. A long OSL means decode dominates.
- Your own data: ISL about 1,400 with output about 100 was prefill-bound. Short chat was not.
- [ ] **Self-check:** given ISL 200 / OSL 800 and ISL 3,000 / OSL 100, which phase dominates in each, and why?

### 2. Metrics and SLOs

- **TTFT** (time to first token), **ITL** (time between tokens, also called TPOT), **end-to-end latency**.
- **Throughput** (tokens/s, requests/s) vs **goodput** (only requests that meet the SLO).
- Why p95 and p99 matter and averages hide problems.
- Example from the TA: TTFT ≤ 1 s and ITL ≤ 20 ms. See [[SLO Profiles]].
- [ ] **Self-check:** why did our long-prompt runs show healthy throughput while users waited 40+ seconds?

### 3. KV-cache memory and sizing

- Formula: `2 × layers × KV heads × head dim × bytes per value` per token.
- Grouped-query attention (GQA) is why KV heads are far fewer than attention heads.
- GPU memory budget: model weights + KV-cache + activations and overhead.
- Worked example you already have: Qwen2.5-1.5B in FP16 needs 28,672 bytes per token, so about 313,888 tokens fit in 8.38 GiB.
- [ ] **Self-check:** compute the KV bytes per token for a 7B model from its config file, and how many 2,048-token sequences fit on a 15 GB T4 after the weights.

### 4. How vLLM works

- **Continuous batching:** requests join and leave a batch at every step.
- **PagedAttention:** KV memory in fixed-size blocks, so it doesn't fragment.
- **Prefix caching:** reuse stored KV blocks for shared prompt starts.
- **Chunked prefill:** split long prompts into pieces and mix them with decode steps.
- Flags to recognise: `--max-num-batched-tokens`, `--max-num-seqs`, `--block-size`, `--max-model-len`, `--gpu-memory-utilization`, `--enable-prefix-caching` (and its `--no-` form), `--kv-cache-dtype`.
- The TA offered to share slides on paged attention and chunked prefill, so ask for them.
- [ ] **Self-check:** why does prefix caching also lower per-token time under load, as we saw (53 ms vs 280 ms at 32 users)?

### 5. Load-testing basics

- **Closed loop:** N users each wait for a reply before asking again. **Open loop:** requests arrive at a set rate whatever the server is doing.
- Concurrency (in-flight requests) is not the same as the number of people. Real users pause to read, which is "think time".
- **Little's law:** concurrency = arrival rate × time in system.
- Warm-up runs, and why reusing prompts across runs contaminates cache-dependent results (our earlier bug).
- [ ] **Self-check:** if a server takes 4 s per request and 10 requests are in flight, what request rate is it handling?

## Tier 2: during the first week of experiments

|#|Topic|Why|
|---|---|---|
|6|**AIPerf**|Your main harness. Its docs include tutorials on goodput, sequence distributions, multi-run confidence intervals and server metrics.|
|7|**vLLM server operation:** logs, `/metrics`, starting in its own session|Avoids the interrupted-server problem|
|8|**Quantisation basics:** AWQ, GPTQ, INT4, FP8, and how to check quality loss|For the INT4 experiment (M4)|
|9|**Benchmark hygiene:** repeats, confidence intervals, run log, reproducibility|Keeps the comparisons trustworthy|
|10|**Hugging Face `generate()` and FastAPI serving**|For the weak baseline (M3)|

- [ ] **Self-checks:**
    - Run one AIPerf profile and explain each line of its output.
    - Name two things that can make a quantised model "faster but worse".
    - Explain why you repeat headline runs three times but exploratory ones only once.

## Tier 3: before the nice-to-have and stretch items

|#|Topic|Used for|
|---|---|---|
|11|**Back-of-envelope roofline:** decode is memory-bandwidth-bound|N4 (two-number model)|
|12|**Capacity modelling:** prefill rate, decode rate, queueing, simple regression|M5, the calculator|
|13|**Tensor vs data parallelism:** all-reduce, PCIe vs NVLink|S1, S2|
|14|**Speculative decoding basics**|S5|
|15|**RAG pipeline basics:** embeddings, vector search, prompt assembly|S4|

> [!tip] A good exercise for topic 11  
> Decode reads all the model weights (about 3 GB) for every token. Divide that by the T4's memory bandwidth (about 320 GB/s, but check the spec sheet) and compare it with your measured 17-21 ms per token. The gap tells you how much overhead the engine adds on top of the hardware limit.

## What you can skip

> [!warning] Not needed for this project
> 
> - CUDA kernel programming, GPU assembly
> - Nsight and kernel-level profiling. The TA's reasoning: in a busy vLLM engine, prefill and decode blend together, so a trace doesn't show clean sections.
> - Paper-style novelty and statistics beyond repeats and a run log

If you want an inside look at GPU programming anyway, the [[GPU MODE]] lectures are optional extra reading.

## Suggested study schedule

|When|Who|Do|
|---|---|---|
|Before session|Each person|Topics 1 and 2, then write a one-page cheat sheet|
|Before session|Split|You: topic 4. Colleague: topic 5. Third member: topic 3.|
|Day 1 of experiments|Everyone|A 30-minute teach-back of each Tier 1 topic|
|Week 1|Split|Topics 6-10 as each task needs them|
|Before stretch items|Owner of each|The relevant Tier 3 topic|

## Good sources

- **vLLM documentation:** the architecture and optimisation pages
- **PagedAttention paper** (Kwon et al.), introduction and design sections only
- **AIPerf docs:** the tutorials listed above
- **Model config files** on Hugging Face (layers, KV heads, head dimension), which you need for topic 3
- **The TA's slides** (paged attention, chunked prefill)

Check versions: vLLM and AIPerf both change fast, so prefer the docs for the version you actually installed.

> [!question] Next up
> 
> - A one-page cheat sheet (formulas, metric definitions, flag list) for the three of you
> - Worked KV-cache sizing examples for 0.5B, 1.5B, 3B and 7B models, for [[Capacity Calculator]]
> - Quiz questions for each Tier 1 topic as a self-test