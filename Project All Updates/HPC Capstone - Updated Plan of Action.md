---

# HPC Capstone - Updated Plan of Action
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

## Project overview: capacity planning for LLM serving

This project asks: **How many simultaneous chatbot users can one GPU serve before responses become too slow?**

The GPU is treated like a restaurant kitchen:

- A few customers represent light load and receive smooth service.
- Too many customers make orders pile up and increase waiting time.
- Deploying an internal chatbot at a company requires a GPU purchase decision. The project replaces guesswork with measured capacity and a reproducible prediction method.

The project answers four questions:

1. **How many users can one GPU handle** before answers become too slow?
2. **What limits it?** Is it reading the question, generating the answer, or memory?
3. **Which settings help most?** For example, prefix caching, batching, and quantisation.
4. **Can we build a calculator** that predicts performance for a new model or workload?

This fits the course's LLM inference and serving theme because it includes a working baseline, profiling, optimisation, benchmarks, and reproducible code.

## Environment and setup

The project currently uses:

- Kaggle free GPU environments
- One or two Tesla T4 GPUs
- Qwen 1.5B as the initial model
- vLLM for inference serving
- Python load-generation scripts
- CSV files for run results
- Markdown notes and an experiment journal

Kaggle sessions reset, so vLLM, model downloads, and build caches must be recreated for later sessions. Each environment must be recorded so results remain comparable.

## How the experiment works

The load generator simulates many users sending requests at the same time. A test can use 1, 2, 4, 8, 16, 32, or more simultaneous users.

For every run, the project records:

- Throughput in output tokens per second
- Requests per second
- Time to first token (TTFT)
- Inter-token latency (ITL)
- p50, p95, and p99 latency
- GPU memory usage
- vLLM KV-cache usage and queue metrics
- Prompt length, output length, and cache hit ratio

The two primary workload types are:

- Short chat prompts
- Long, mostly unique documents

## Current findings

Short chat traffic produced approximately 1,020 words/s at 40 users. Long unique-document traffic produced approximately 143 words/s at 40 users. The same GPU therefore showed a roughly 7× difference across workloads.

For long unique prompts:

- The GPU began to struggle at roughly 4–6 simultaneous users.
- Reading a long prompt took approximately 0.6 seconds on its own.
- Most GPU work came from prefill rather than output decoding.

These results are preliminary. Earlier contaminated runs reused prompts across concurrency levels. A clean run resets caches and uses fresh prompts before each load level.

### Prefix-caching experiment

Prefix caching stores already processed prompt prefixes, allowing later requests that share a document to reuse computation.

| Concurrent users | Throughput, caching OFF | Throughput, caching ON | Gain |
|---:|---:|---:|---:|
| 2 | 52 tok/s | 100 tok/s | 1.9× |
| 8 | 78 tok/s | 281 tok/s | 3.6× |
| 16 | 83 tok/s | 405 tok/s | 4.9× |
| 32 | 84 tok/s | 480 tok/s | 5.7× |

Prefix caching was especially effective in this experiment because every request used the same document. It is the project's best-case result. Real traffic will mix reusable and unique content, so the final report should include cache hit-rate levels and mixed workloads.

The caching ON side had not reached a clear ceiling at 32 users. Its p95 latency was 3.9 seconds, compared with 37 seconds with caching OFF.

## Step-by-step process

### 1. Build a reproducible baseline

Build a plain Hugging Face `generate()` server that handles requests one at a time. This is the weak baseline for vLLM comparisons.

The baseline should provide:

- The same model and model precision
- The same prompts and output limits
- The same latency and throughput metrics
- The same one-GPU environment

### 2. Measure traffic under an SLO

The project should define explicit SLOs, for example:

- TTFT at or below an agreed threshold
- Inter-token latency at or below an agreed threshold
- p95 latency under an agreed limit

This converts a latency table into a capacity answer: the highest load that meets the SLO.

### 3. Compare serving configurations

Change one serving setting at a time:

- Prefix caching ON/OFF
- Chunked prefill
- `--max-num-batched-tokens`
- `--max-num-seqs`
- Paged KV-cache block size
- KV-cache dtype
- INT4 weight quantisation
- Model size
- CUDA graphs or `torch.compile`
- Tensor parallelism across two T4 GPUs

Every official comparison should use the same model, prompts, output limits, and load script.

### 4. Profile and explain results

Use GPU and serving telemetry to explain why performance changes:

- GPU utilisation and memory utilisation
- vLLM KV-cache consumption
- Queue depth and preemptions
- Prefix-cache hit ratio
- Prefill and decode time
- PyTorch Profiler traces
- `nvidia-smi` time-series samples

The profiler run should test whether a result is genuinely prefill-bound, decode-bound, memory-bound, or limited by queueing.

### 5. Build a capacity calculator

The calculator combines measured and derived quantities:

- KV-cache memory formula
- Prefill speed
- Decode speed
- Prompt and output lengths
- Cache hit ratio
- Queueing and Little's law
- Model and GPU memory

It should predict throughput or supported users for an unseen configuration, with the prediction checked against a held-out experiment.

### 6. Improve experimental rigour

Repeat headline configurations at least three times. Report medians or averages with confidence intervals. Change only one variable at a time and keep the following run log fields:

- Date
- Model
- Precision or quantisation
- Server flags
- Prompt workload
- Concurrency levels
- Output CSV path
- Package versions
- Cache state
- One conclusion

### 7. Produce the final report

The final deliverables should include:

- Reproducible scripts or notebooks
- Weak-baseline versus tuned-capacity comparison
- p50/p95/p99 latency plots
- Prefix-cache and mixed-workload results
- GPU profiles
- At least two measured optimisation techniques
- A capacity table
- A predictive calculator validated on unseen runs
- A run log and written explanation of trade-offs

## M0 MUST (core deliverables)

| # | Task | Output |
|---|---|---|
| M0 | Rebuild the environment. Each teammate reproduces one reference run on their own account. | Frozen versions file and matching numbers |
| M1 | Lock the harness: AIPerf, cross-checked against our script on one run. Freeze about 200 prompts. Reset the cache between runs. | One command that reproduces every result |
| M2 | Write the SLOs: **strict** (for example, TTFT ≤ 1 s, ITL ≤ 20 ms) and **relaxed** (for example, TTFT ≤ 2 s, ITL ≤ 50 ms). | SLO tables |
| M3 | Baseline arc: Hugging Face `generate()` one request at a time, then vLLM defaults, then vLLM tuned. | Capacity under each SLO at each stage |
| M4 | Run at least **five** single-change experiments, each with a hypothesis, result and lesson (see list below). | Experiment journal and an ablation table |
| M5 | Capacity calculator v1: KV-cache formula for the memory ceiling, plus measured prefill and decode speeds and SLOs for the latency ceiling. Test it on 2–3 unseen configurations. | "Predicted vs measured" table |
| M6 | Packaging: run log, CSVs, plots, short report. Write as you go. | Report and repo |

**M4 candidate experiments**

- [x] Prefix caching ON/OFF (done: 1.9× to 5.7× throughput)
- [ ] Chunked prefill and `--max-num-batched-tokens`
- [ ] `--max-num-seqs`
- [ ] INT4 weights (AWQ or GPTQ) with a quick quality check
- [ ] `--max-model-len` or block size

> [!tip] Compare requests/s, not tokens/s
> Tokens/s depends on how long each answer is, so it misleads across workloads.

## NICE TO HAVE (about 10 GPU-hours)

| # | Task | Why |
|---|---|---|
| N1 | **Model-size ladder:** 0.5B, 1.5B, 3B | Tests whether the calculator generalises (only the KV formula changes) |
| N2 | **Realistic traffic:** ShareGPT prompts and Poisson or bursty arrivals. AIPerf supports ShareGPT, several arrival patterns and BurstGPT trace replay. | Real arrivals change the closed-loop numbers |
| N3 | **ISL × OSL grid** | The TA's quick test for where time goes, as a users-per-GPU heatmap |
| N4 | **Two-number model:** measure prefill speed (tokens/s) and decode speed (ms/token) with one request at a time, then predict TTFT and ITL | Cheap, explains your results, matches the TA's method |
| N5 | **KV-cache dtype test** (INT8 KV-cache if offered) | Untested on T4, and either result is a journal entry |
| N6 | **Cost framing:** tokens per GPU-hour and cost per million tokens at an assumed hourly price | Enterprise angle (label the price as an assumption) |
| N7 | **CUDA graphs vs `--enforce-eager`, GPU memory fraction sweep** | Teaches how the engine allocates memory |

## STRETCH (bold items, about 15 GPU-hours, only after M0–M6 are done)

| # | Task | Risk | What you learn |
|---|---|---|---|
| S1 | **7B in 4-bit** on one T4, or **tensor parallel across both T4s** with measured scaling efficiency | Medium to high | Real multi-GPU behaviour |
| S2 | **Data parallel vs tensor parallel:** two servers (one per GPU) behind a round-robin router, against TP=2 | Medium | Scale-out vs scale-up decision |
| S3 | **Your own simulator:** a queue plus KV-block allocator fed by your measured prefill and decode rates, compared with real runs | Medium | Why the engine behaves as it does |
| S4 | **End-to-end enterprise RAG app** on your own domain documents | Medium | Where time goes in a whole application |
| S5 | **Speculative decoding** with a draft model | Medium | When it helps, and when load makes it worse |
| S6 | **CPU and edge comparison:** same workload on laptops or the Pi with llama.cpp | Low to medium | Capacity across hardware classes |

> [!warning] Not verified yet
> AIPerf on Kaggle's Python 3.13, FP8 KV-cache on a T4, tensor parallelism on Kaggle 2×T4, and vLLM 0.33 flags for speculative decoding. A failure becomes a journal entry, not a setback.

## Your own learning curve

> [!note] The “own flavour” part
> Teams that show their reasoning and corrections usually look stronger than teams that show only polished plots. It also fits the TA's "tried 100 ways" attitude.

- **Mistakes and corrections:** the cache-contamination bug, the mistaken “knee at 40 users” conclusion, a server killed by a notebook interrupt, and tokens/s misleading when output lengths differ.
- **Surprises:** memory allows about 153 full-length sequences, but the latency SLO allows 4–6 for unique long prompts. Prefix caching improves per-token time as well as first-token time.
- **A one-page “what we'd do differently” list.**

## Rules for every experiment

1. Change **one** thing at a time.
2. Write the hypothesis **before** the run.
3. Reset the cache or restart the server between runs.
4. Log: date, server flags, command, and output file.
5. Repeat headline comparisons 3 times (exploratory runs can be single).
6. Don't press stop on a running test cell.

## Team split

| Track | Owner | Scope |
|---|---|---|
| A. Serving and tuning | you | M3, M4, N1, N5, N7, S1, S2, S5 |
| B. Harness, data, traffic | colleague | M1, M2, N2, N3, S6 |
| C. Calculator, analysis, report | shared or third member | M5, M6, N4, N6, S3, S4 |

> [!tip] Avoiding collisions
> One person owns each file, and all results go into one shared folder in the same CSV format.

## Suggested order

1. **M0, M1, M2.** Don't start experiments before these exist.
2. **M3, then M4.**
3. **N4, N3, N1**, then **M5**.
4. **Stretch** in order of interest. S2 and S1 first, since they use both T4s.
5. **M6 throughout**, with the last stretch before submission reserved for the report.

> [!question] Open items
>
> - Final submission deadline (decides how much stretch fits)
> - Hugging Face baseline server for M3
> - Script that turns AIPerf exports into the capacity-under-SLO table
