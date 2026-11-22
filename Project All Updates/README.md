# LLM Serving Capacity Planning on a Single GPU

## Project summary

This HPC capstone project measures how many simultaneous chatbot users can be served by one GPU and develops a reproducible method for predicting capacity. We treat the GPU as a fixed resource: when load increases, the serving system must balance prompt processing, token generation, memory, queueing, and latency targets.

The project uses **vLLM**, **Qwen 1.5B**, and **NVIDIA T4 GPUs** on Kaggle to benchmark real LLM inference under controlled synthetic workloads. It combines systems experimentation, GPU profiling, optimisation, and capacity modelling rather than relying on benchmark reports or theoretical estimates alone.

## Core question

> How many simultaneous users can one GPU serve before response latency exceeds an agreed service-level objective (SLO)?

The project answers four connected questions:

1. **Capacity:** How many users can one GPU support under short-chat and long-document workloads?
2. **Bottlenecks:** Which stage limits performance—prompt prefill, token decoding, memory, or queueing?
3. **Optimisation:** Which serving settings and techniques provide the largest measured improvement?
4. **Prediction:** Can a calculator estimate throughput or supported users for a new workload or configuration?

## Why it matters

An organisation deploying an internal chatbot must decide how many GPUs to purchase and what serving settings to use. The project replaces guesswork with measured capacity, explicit latency targets, and a reproducible prediction process.

A restaurant kitchen is the working analogy:

- A few customers receive smooth service.
- Too many customers create a queue and increase waiting times.
- The kitchen's useful capacity depends on both workload and process efficiency.

## Scope and technical environment

- **Model:** Qwen 1.5B
- **Serving engine:** vLLM
- **Hardware:** Tesla T4 GPUs on Kaggle
- **Load generator:** Python-based concurrent request driver
- **Measurements:** throughput, requests/second, TTFT, TPOT/ITL, p50/p95/p99 latency, GPU memory, KV-cache usage, queue depth, and cache hit ratio
- **Workloads:** short chat prompts and long mostly unique documents
- **Language and tooling:** Python, vLLM, Hugging Face, PyTorch, CSV/JSON experiment logs, and plotting scripts

## Experimental approach

Each official comparison changes one variable while keeping the model, prompts, output limits, and load generator consistent.

The project follows this sequence:

1. Establish a weak baseline using plain Hugging Face `generate()`.
2. Measure vLLM with default settings.
3. Apply one optimisation at a time.
4. Define strict and relaxed latency SLOs.
5. Record capacity as the highest load that satisfies the SLO.
6. Profile GPU and serving behaviour to explain the result.
7. Repeat important runs and report confidence intervals.
8. Build and validate a capacity calculator on unseen configurations.

## Current findings

These are preliminary results from initial clean runs and will be repeated for a final report.

| Workload or configuration | Observed result |
| --- | --- |
| Short chat traffic at 40 users | Approximately 1,020 words/second |
| Long unique-document traffic at 40 users | Approximately 143 words/second |
| Long unique prompts | The GPU begins to saturate at roughly 4–6 simultaneous users |
| Long-prompt prefill | Approximately 0.6 seconds of prompt-processing time in isolation |
| Prefix caching ON vs OFF | 1.9× at 2 users and 5.7× at 32 users |
| Prefix-caching OFF throughput | Approximately 84 tokens/second at 32 users |
| Prefix-caching ON throughput | 480 tokens/second at 32 users, with no clear ceiling yet |
| Prefix-caching p95 latency at 32 users | 3.9 seconds ON vs 37 seconds OFF |

Prefix caching is especially effective when many requests share the same document. Real enterprise traffic may mix reusable and unique content, so the final analysis will include cache hit-rate levels and mixed workloads.

## Planned optimisations

- Prefix caching ON/OFF
- Chunked prefill and batching-token limits
- Maximum concurrent sequences
- Paged KV-cache block size
- KV-cache dtype
- INT4 weight quantisation with a quality check
- CUDA graphs or `torch.compile`
- Tensor parallelism across two T4 GPUs
- Model-size scaling

At least two optimisations must be applied and measured. Profiling evidence will be used to distinguish prefill-bound, decode-bound, memory-bound, and queue-bound behaviour.

## Capacity model

The predictive component combines:

- KV-cache memory requirements
- Prefill and decode speed measurements
- Prompt and output lengths
- Cache hit ratio
- TTFT and ITL SLOs
- Queueing behaviour and Little's law
- Model and GPU memory constraints

The first calculator will be checked against held-out runs. Results will be reported as predicted versus measured throughput or supported users, including the error and its likely cause.

## Deliverables

- Reproducible load-generation and serving scripts
- Frozen package versions and run commands
- Weak-baseline versus tuned-capacity comparison
- p50/p95/p99 latency plots
- Prefix-cache and mixed-workload results
- GPU and vLLM profiling evidence
- At least two measured optimisation techniques
- A capacity table under strict and relaxed SLOs
- A predictive calculator validated on unseen configurations
- A run log and written explanation of system trade-offs

## Repository contents

This folder contains project updates and supporting experimental material:

- `Project - First experiment results.md` — early prefix-caching measurements
- `Project update - sat Nov 21.md` — team-facing project briefing
- `project Next steps.md` — the staged ambition and next-experiment plan
- `Project Exp 1/` — scripts, Kaggle notebooks, environment snapshots, and result CSVs

## Source

- GitHub Copilot conversation: <https://github.com/copilot/c/1fa441fc-3c05-43b7-95cc-52f479105e0e>
- Main project plan: `../HPC Capstone - Updated Plan of Action.md`
