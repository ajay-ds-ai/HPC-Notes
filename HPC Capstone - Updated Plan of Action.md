---

## title: HPC Capstone - Updated Plan of Action
tags: [hpc-capstone, llm-serving, plan, vllm]  
created: 2026-11-22  
status: active  
related: ["[[HPC Capstone]]", "[[Smoke Test Results]]", "[[Kaggle Setup]]", "[[SLO Profiles]]", "[[Experiment Journal]]", "[[Capacity Calculator]]", "[[Study Topics]]"]

# Updated plan of action

> [!summary] Objective  
> **Maximise output tokens/s per GPU while keeping TTFT and inter-token latency (ITL) inside agreed SLOs. Then build a calculator that predicts how many users one GPU can serve.**  
> This follows the TA's framing: pick an objective, start from a weak baseline, change one thing at a time, learn from each step. Hardware doesn't matter, and learning is the goal.

> [!success] Definition of done  
> A weak baseline, a tuned configuration, written SLOs, a capacity table, a calculator checked against unseen runs, and an experiment journal that tells the story.

## MUST (core deliverable, about 10-15 GPU-hours)

|#|Task|Output|
|---|---|---|
|M0|Rebuild the environment. Each teammate reproduces one reference run on their own account.|Frozen versions file, matching numbers|
|M1|Lock the harness: AIPerf, cross-checked against our script on one run. Freeze about 200 prompts. Reset the cache between runs.|One command that reproduces every result|
|M2|Write the SLOs: **strict** (TA's example: TTFT ≤ 1 s, ITL ≤ 20 ms) and **relaxed** (for example TTFT ≤ 2 s, ITL ≤ 50 ms). See [[SLO Profiles]].|SLO table|
|M3|Baseline arc: Hugging Face `generate()` one request at a time, then vLLM defaults, then vLLM tuned.|Capacity under each SLO at each step|
|M4|At least **five** single-change experiments, each with hypothesis, result and lesson (see list below).|[[Experiment Journal]] and an ablation table|
|M5|Capacity calculator v1: KV-cache formula for the memory ceiling, plus measured prefill and decode speeds and SLOs for the latency ceiling. Test it on 2-3 unseen configurations. See [[Capacity Calculator]].|"Predicted vs measured" table|
|M6|Packaging: run log, CSVs, plots, short report. Write as you go.|Report and repo|

**M4 candidate experiments**

- [x] Prefix caching ON/OFF (done: 1.9× to 5.7× throughput)
- [ ] Chunked prefill and `--max-num-batched-tokens`
- [ ] `--max-num-seqs`
- [ ] INT4 weights (AWQ or GPTQ) with a quick quality check
- [ ] `--max-model-len` or block size

> [!tip] Compare requests/s, not tokens/s  
> Tokens/s depends on how long each answer is, so it misleads across workloads.

## NICE TO HAVE (about 10 GPU-hours)

|#|Task|Why|
|---|---|---|
|N1|**Model-size ladder:** 0.5B, 1.5B, 3B|Tests whether the calculator generalises (only the KV formula changes)|
|N2|**Realistic traffic:** ShareGPT prompts and Poisson or bursty arrivals. AIPerf supports ShareGPT, several arrival patterns and BurstGPT trace replay.|Real arrivals change the closed-loop numbers|
|N3|**ISL × OSL grid**|The TA's quick test for where time goes, as a users-per-GPU heatmap|
|N4|**Two-number model:** measure prefill speed (tokens/s) and decode speed (ms/token) with one request at a time, then predict TTFT and ITL|Cheap, explains your results, matches the TA's method|
|N5|**KV-cache dtype test** (`--kv-cache-dtype fp8`, INT8 if offered)|Untested on T4, and either result is a journal entry|
|N6|**Cost framing:** tokens per GPU-hour and cost per million tokens at an assumed hourly price|Enterprise angle (label the price as an assumption)|
|N7|**CUDA graphs vs `--enforce-eager`, GPU memory fraction sweep**|Teaches how the engine allocates memory|

## STRETCH (bold items, about 15 GPU-hours, only after Must is done)

|#|Task|Risk|What you learn|
|---|---|---|---|
|S1|**7B in 4-bit** on one T4, or **tensor parallel across both T4s** with measured scaling efficiency|Medium to high|Real multi-GPU behaviour|
|S2|**Data parallel vs tensor parallel:** two servers (one per GPU) behind a round-robin router, against TP=2|Medium|The scale-out vs scale-up decision|
|S3|**Your own simulator:** a queue plus KV-block allocator fed by your measured prefill and decode rates, compared with real runs|Medium|Why the engine behaves as it does|
|S4|**End-to-end enterprise RAG app** on your own domain documents|Medium|Where time goes in a whole application|
|S5|**Speculative decoding** with a draft model|Medium|When it helps, and when load makes it worse|
|S6|**CPU and edge comparison:** same workload on laptops or the Pi with llama.cpp|Low to medium|Capacity across hardware classes|

> [!warning] Not verified yet  
> AIPerf on Kaggle's Python 3.13, FP8 KV-cache on a T4, tensor parallelism on Kaggle 2×T4, and vLLM 0.33 flags for speculative decoding. A failure becomes a journal entry, not a setback.

## Your own learning curve (put this in the report)

> [!note] The "own flavour" part  
> Teams that show their reasoning and corrections usually look stronger than teams that show only polished plots. It also fits the TA's "tried 100 ways" attitude.

- **Mistakes and corrections:** the cache-contamination bug (exposed by a TTFT of 587 ms at 1 user against 100 ms at 10 users), the mistaken "knee at 40 users" conclusion, a server killed by a notebook interrupt, and tokens/s misleading when output lengths differ.
- **Surprises:** memory allows about 153 full-length sequences, but the latency SLO allows 4-6 for unique long prompts. Prefix caching improved per-token time as well as first-token time.
- **A one-page "what we'd do differently" list.**

## Rules for every experiment

1. Change **one** thing at a time.
2. Write the hypothesis **before** the run.
3. Reset the cache or restart the server between runs.
4. Log: date, server flags, command, output file.
5. Repeat headline comparisons 3 times (exploratory runs can be single).
6. Don't press stop on a running test cell.

## Team split

|Track|Owner|Scope|
|---|---|---|
|A. Serving and tuning|you|M3, M4, N1, N5, N7, S1, S2, S5|
|B. Harness, data, traffic|colleague|M1, M2, N2, N3, S6|
|C. Calculator, analysis, report|shared or third member|M5, M6, N4, N6, S3, S4|

> [!tip] Avoiding collisions  
> One person owns each file, and all results go into one shared folder in the same CSV format.

## Suggested order

1. **M0, M1, M2.** Don't start experiments before these exist.
2. **M3, then M4.**
3. **N4, N3, N1**, then **M5**.
4. **Stretch** in order of interest. S2 and S1 first, since they use both T4s.
5. **M6** throughout, with the last stretch before submission reserved for the report.

> [!question] Open items
> 
> - Final submission deadline (decides how much stretch fits)
> - Hugging Face baseline server for M3 (I can write it next)
> - Script that turns AIPerf exports into the capacity-under-SLO table

