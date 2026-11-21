## Be bolder, but in stages

What you ran was not a simulation of the model. It was a real model on a real GPU, driven by synthetic traffic. Being bolder means three upgrades: a bigger model, real traffic and real data, and more of your own work on top of vLLM’s defaults.

You’ve used about 2.3 of 30 hours, so quota isn’t the constraint. The real risk is spreading out before the core deliverable exists. So go in stages, and don’t start a stage until the previous one is done.

### The ambition ladder

| Stage                         | What                                                                                                                 | Gate to move on                       |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| **1. Core** (must finish)     | Real baseline (Hugging Face `generate()`), vLLM ablations, profiling, predictive model on the 1.5B model             | Baseline vs optimised, with plots     |
| **2. Bolder** (aim for this)  | Model-size ladder (0.5B, 1.5B, 3B, and 7B in 4-bit), real traffic and datasets, 2×T4 tensor parallel, quality checks | Stage 1 results saved and repeated 3× |
| **3. Stretch** (only if time) | Your own KV-allocator or scheduler simulator driven by real traces, speculative decoding                             | Stages 1-2 finished                   |

The 7B model in FP16 (about 15 GB) won’t fit on one T4, so use a 4-bit version on one GPU, or split it across both T4s. Treat the 2-GPU split as an experiment to attempt, not a promise: the PCIe link is slower than NVLink and vLLM’s multi-GPU behaviour on Kaggle may need work.

### Techniques to cover in the project

**Measurement and profiling**

| Technique                                                                                | Status |
| ---------------------------------------------------------------------------------------- | ------ |
| Closed-loop load test, TTFT/TPOT/p50-p99                                                 | Done   |
| Open-loop load (Poisson, bursty arrivals, think time)                                    | To do  |
| Goodput under a latency SLA, not just throughput                                         | To do  |
| Real workloads: chat-style (such as ShareGPT-like data), document Q&A, mixed reuse ratio | To do  |
| vLLM `/metrics`: KV-cache usage, queue depth, preemptions, prefix hit rate               | To do  |
| Time-series GPU sampling (pynvml or `nvidia-smi dmon`)                                   | To do  |
| PyTorch Profiler trace of prefill vs decode                                              | To do  |
| Back-of-envelope roofline (T4 bandwidth and compute)                                     | To do  |
| Cross-check with vLLM’s own benchmark tool (check the current command in its docs)       | To do  |

**Optimisation techniques (you need at least two applied and measured)**

| Technique                                                                | Status |
| ------------------------------------------------------------------------ | ------ |
| Baseline: unbatched Hugging Face `generate()` vs continuous batching     | To do  |
| Prefix caching ON/OFF                                                    | Done   |
| Chunked prefill and `--max-num-batched-tokens` / `--max-num-seqs` tuning | To do  |
| Paged KV-cache: block size, fragmentation analysis                       | To do  |
| Weight quantisation (AWQ/GPTQ INT4) with a quality check                 | To do  |
| KV-cache dtype options (check what the T4 allows)                        | To do  |
| CUDA graphs / `torch.compile` on vs off                                  | To do  |
| Tensor parallelism across 2×T4 (scaling efficiency)                      | To do  |
| Model-size scaling (0.5B to 7B)                                          | To do  |

**Modelling and rigour**

- KV-cache size formula (done), a prefill-rate model (about 2,400 tokens/s measured so far), a decode-time model, and a queueing view (Little’s law)
- A regression model of users per GPU, validated on held-out configurations
- 3 repeats with confidence intervals, a run log, a frozen `requirements` file and one script that regenerates every plot

### Topics to study before the next session (priority order)

|#|Topic|Time|Why|
|---|---|---|---|
|1|Prefill vs decode, memory-bound vs compute-bound, roofline basics|1-2 h|It explains most of your results so far|
|2|vLLM internals: scheduler, PagedAttention, block manager, prefix caching, chunked prefill, and the flags that control them|2 h|You’ll tune these|
|3|Open vs closed-loop load, Little’s law, utilisation vs latency|1 h|Makes your “users per GPU” definition defensible|
|4|Quantisation (AWQ, GPTQ, INT8) and how to check accuracy loss|1-2 h|For the quantisation ablation|
|5|Profiling: reading a PyTorch Profiler trace and vLLM metrics|1-2 h|Turns hypotheses into evidence|
|6|Benchmark rigour: percentiles, goodput, repeats, confidence intervals|1 h|What evaluators judge|
|7|Tensor parallelism basics (all-reduce, PCIe vs NVLink)|1 h|Only for the 2-GPU experiment|
|8|Datasets and evaluation: chat and long-document datasets, a quick perplexity or benchmark check|1 h|For the “real data” upgrade|
|9|Optional: speculative decoding, FlashAttention concept|1 h|Stretch goals|

### Suggested split across the three of you

- **Person A:** vLLM tuning, quantisation, model-size ladder
- **Person B:** load generator upgrades (open-loop, real datasets), profiling, metrics
- **Person C:** models, statistics, plots, the report

Each person runs experiments on their own Kaggle account and shares results through a common folder.

### My recommendation for the next session

Don’t jump straight to a 7B model. In order:

1. Rebuild the server and run the ON-side ceiling test (48, 64, 96 users).
2. Build the Hugging Face baseline, so your improvements are measured against something you chose.
3. Then try the 3B model with the same workloads. If that goes smoothly, add 7B-AWQ.

If you want, I can write the Hugging Face baseline server and the open-loop load generator next, so they’re ready before you start the session.


### Next session checklist

1. Open the notebook, set the accelerator to **T4 ×2**, and turn Internet on.
2. Upload the new `capacity_smoke_test.py` as a dataset (or paste it with `%%writefile`), then copy it into `/kaggle/working`.
3. Reinstall vLLM (`!pip install -q vllm`). **Notebook disks reset, so the install, the model download and the compile cache are all gone.** Expect 10-15 minutes before the server is up.
4. Run `!pip freeze > /kaggle/working/requirements_frozen.txt` and download it with your results.
5. Start the server in its own session, as in the earlier cell with `start_new_session=True`.


### Suggested next experiments (in order)

1. **Find ON’s ceiling:** `--concurrency 48,64,96 --requests-per-level 120` with caching ON.
2. **Mixed hit-rate workload:** a workload where, say, 50% of requests share the document and 50% are unique. That produces the intermediate curve your model needs. I can add this to the script (a `--reuse-ratio` option) if you want it.
3. **Chunked-prefill and batching knobs:** sweep `--max-num-batched-tokens` (for example 512, 1024, 2048, 4096) with caching OFF on long-unique. Since the bottleneck is prefill, this is where you might get a second, tunable improvement.
4. **Real baseline:** a plain Hugging Face `generate()` server, so continuous batching and paging can be shown as gains, not defaults.
5. **INT4 weights:** as a hypothesis to test, quantisation may help decode but do little for prefill on a T4.
6. **Profiler run:** PyTorch Profiler on a short loaded run, to turn the “prefill-bound” hypothesis into evidence.