# Experiment journal

Dated, honest, and short. Each entry covers: what ran, what we expected, what happened, what we
changed. Mistakes stay in: they are part of the method.

## 2026-11-15 — Kaggle smoke test (vLLM 0.33.0, Qwen2.5-1.5B, T4)
- **Ran:** short, shared-prefix, long and long-unique workloads at 1–80 users; prefix caching ON vs OFF.
- **Expected:** a "knee" near 40 users for every workload.
- **Happened:** the knee depends entirely on the workload: short chat still scales at 40 users;
  unique 1,400-token documents saturate at 4–6 users and ~1.5 req/s.
- **Mistake 1, cache contamination.** The first long-unique run reused prompt *i* at every level, so
  levels ≥ 10 hit the prefix cache (TTFT dropped from 0.59 s to 0.10 s while load rose, which is
  impossible). Fixed with a per-level offset and later with per-run salts. The run is kept but marked invalid.
- **Mistake 2, server killed by a notebook interrupt.** Interrupting a cell killed the vLLM child process.
  Fixed with `start_new_session=True`.
- **Mistake 3, tokens/s across workloads.** Answer lengths differed (60 vs ~100 tokens), so tokens/s
  ranked configurations wrongly. Compare requests/s, or fix the output length (now the default).
- **Surprise:** prefix caching also cut per-token time (280 → 53 ms at 32 users), not only TTFT,
  because prefill chunks no longer interrupt decode iterations.

## 2026-11-22 — Analysis of the smoke-test data
- **First principles held:** KV bytes/token = 2·28·2·128·2 = 28,672 B; predicted KV capacity within
  0.05% of vLLM's log. Decode at B = 1 is 1 FLOP/byte against a T4 ridge of 203: memory-bound by a factor of 200.
- **Queueing:** past the knee, p50 latency ≈ N / X_max (operational-analysis bound) to within 1–5%.
- **Methodology flaw found:** the old harness computed throughput as requests / total wall time, so at
  N = 80 with 160 requests (2 per user) ramp-up and drain dominate. The new harness uses a steady-state
  window; the simulator has a `legacy` mode that replays the old procedure so old data stay usable.
- **Model iterations (kept for the report, because the failures are informative):**
  1. A single prefill rate (tok/s) predicted 0.44 s TTFT for 40 short prompts; measured 0.10 s.
     So per-token prefill cost depends on length: attention grows with L².
  2. Linear + quadratic prefill, additive decode cost: held-out throughput error 11–26%. The model
     charged decode work on top of prefill work in mixed batches.
  3. Per-iteration roofline, max(T·c1, t_w): decode tokens ride along in the prefill GEMM's weight read.
     With the legacy measurement mode and a warm prefix cache, held-out throughput error is 4–15%.
- **What the fitted parameters say:** linear layers reach ~15 TFLOP/s (23% of the 65 TFLOP/s peak);
  attention is ~56% of a 1,400-token prefill but runs at < 1 TFLOP/s; decode attention reads KV at
  ~41 GB/s (13% of 320 GB/s). Hypothesis H2: attention on Turing (Triton backend, no FA2) is the
  real bottleneck. To be tested by profiling, not asserted.
- **Open anomaly:** single-user TPOT (21–23 ms) is *higher* than at 5 users (17 ms) in the short and shared
  runs. Candidates: GPU clocks drop at low utilisation; the first level runs right after warm-up.
  The new harness logs SM clock and power at 2 Hz to decide.

## 2026-11-22 (afternoon): local GPU checks (RTX 3050 Ti Laptop, sm_86, torch 2.14.1+cu126, transformers 5.24)
- **HF baseline server works.** Qwen2.5-0.5B, serial: 0.55 req/s at both 1 and 4 users; TTFT at 4 users
  5.6 s, about 3 x 1.83 s of queueing. Static batching (max 8): 4.0 req/s at 8 users with fixed 64-token answers.
- **Design flaw caught before Kaggle:** with fixed answer lengths, static batching never waits for a
  straggler, so E2 would have flattered the baseline. With lengths of 8–127 tokens, static batching at 8 users
  fell to 2.1 req/s and median TTFT rose from 0.07 s to 1.9 s (head-of-line blocking). E2 now uses
  `chat-varlen` (16–256 tokens).
- **Transformers 5.24 renamed `past_key_values` to `cache`** (old name removed in 5.40). The server now detects which one it has.
- **H2 evidence (attention kernel):** a prefill forward pass with attention forced to three kernels. Fused
  (Flash / memory-efficient) attention is 4–8% of GPU time at 1–2k tokens; unfused (math) attention is
  57–72%. The T4 calibrated share (48–64%) follows the unfused curve. This supports H2; the T4 trace is still needed.
- **Profiler pitfall:** with only CUDA activity captured, the aten::scaled_dot_product_attention op was
  invisible, and name-based kernel matching counted math-backend attention GEMMs as "gemm" (10% instead of 72%).
  Fixed by capturing CPU ops and using the op's inclusive device time.
- **Microbenchmarks (`scripts/microbench.py`, Qwen2.5-0.5B, HF eager, SDPA):**
  - Prefill: t(L) fits a + max(c1·L, t_w) + c2·L²/2 within 1–3%. Linear layers reach 10.6–13.5 TFLOP/s (70–89%
    of the 15.2 TFLOP/s FP16/FP32-accumulate peak; the spread between two runs is laptop clock variation). The
    attention coefficient c2 is about 100× smaller than the T4's calibrated value: fused attention again.
  - Decode: wall time is flat at 28–36 ms for any batch and context, but GPU-busy time (sum of kernel durations)
    is 8.2 ms + 0.33 µs·B·ctx. So **~75% of an eager HF decode step is CPU kernel-launch overhead**: the GPU
    idles between launches. This explains the weak HF baseline and motivates E7 (CUDA graphs).
  - GPU-side decode floor 8.2 ms vs roofline 5.1 ms (weights / 192 GB/s): 62% of DRAM bandwidth. Memory-bound,
    as H3 predicts. KV reads reach only ~37 GB/s effective (19% of peak), the same kind of inefficiency as
    the T4 (13%).
  - Method note: wall-clock CUDA-event timing of a launch-bound step measures the CPU, not the GPU. Always
    report both.

## 2026-11-22 (evening): laptop vLLM (0.19.0, cu128; FlashAttention backend) and our CUDA-graph decoder
- **Why 0.19, not 0.33:** vLLM ≥ 0.20 wheels need the CUDA 13 runtime; the laptop's Windows driver (566.07) supports
  CUDA ≤ 12.7. CUDA 12.8 builds run there (minor-version compatibility). Laptop numbers are a second platform, never mixed with T4 data.
- **Harness integration verified against real vLLM:** fixed output length (all 64), /tokenize, /reset_prefix_cache (200),
  /metrics names, Little's law (N = 1.02 / 8.10 vs 1 / 8), reuse 50% → 52.8% token hit rate.
- **Our CUDA-graph decoder (`servers/graph_decoder.py`):** 3.0–3.3× faster decode steps (30.2 → 9.2 ms at B = 1), equal
  to vLLM's 9.2 ms TPOT and close to the 8.2 ms GPU-busy time. Tokens are 100% identical to an independent greedy reference.
  - Debugging notes worth keeping: (1) comparing against `model.generate()` showed 55% agreement, a false alarm:
    Qwen2.5's generation_config sets repetition_penalty = 1.1 and `generate()` applies it even with do_sample=False.
    The right reference is plain greedy decoding with the default dynamic cache. (2) A step-by-step teacher-forced logit
    comparison (max |Δlogit| ≤ 0.04, same argmax) located the problem in the reference, not the decoder. (3) The prefill
    mask must span the whole static cache; this is now explicit in the code.
- **L7 (vLLM CUDA graphs vs --enforce-eager):** TPOT 8.2 vs 18.6 ms at 1 user (2.2× throughput, p = 0.03); 14.7 vs 20.9 ms at
  32 users. The gap shrinks with batch, as H8 predicts: launch overhead is per step, so batching amortises it.
- **L3 (prefix reuse, 16 users):** 4.45 / 6.85 / 12.2 req/s at reuse 0 / 50 / 100%. The harmonic model of H4 predicts reuse
  50% from the two endpoints as 6.5 req/s (measured 6.85, 5% off). The gain is nonlinear: 50% reuse buys far less than half the benefit.
  Caching OFF with 50% reuse equals caching ON with 0% reuse (1.00–1.09×, not significant), as it should.
- **Method lesson:** 2 repeats × 20 s windows gave throughput CVs of 5–20% and useless CIs (t = 12.7 at n = 2). The Kaggle
  protocol's 3 repeats × 45 s windows is the minimum; laptop clocks add variance the T4 should not have.

## 2026-11-22 (night): enhancements A1 and A2 built (Tier A of the enhancement plan)
- **A1, E13 attention backend:** vLLM ≥ 0.19 picks the attention kernel with `--attention-backend` (the
  VLLM_ATTENTION_BACKEND env var is gone). On the T4 the candidates are TRITON_ATTN (default) and FLEX_ATTENTION.
  E13 measures single-user TTFT at 512 and 1,900 tokens (which isolates the quadratic term) and long-document load at 1/4/8
  users, for both kernels. This closes the H2 loop: profile → hypothesis → change the kernel → measure.
- **A2, our data-parallel router (`servers/router.py`):** an aiohttp streaming reverse proxy with round-robin, join-shortest-queue
  and power-of-two-choices policies. It labels each replica's Prometheus metrics with replica="i" and exports its own in-flight
  and sent counters. `servers/launch_dp.sh` starts one vLLM per GPU and the router, as a single server for run_matrix.
  - Tested with two fake servers (pytest: policies, streaming, metric labels, cache-reset broadcast), and the full
    run_matrix lifecycle with a stand-in `vllm` (start → load → stop, no orphaned processes).
  - Design note: with 2 replicas, power-of-two-choices samples both, so it equals JSQ; E11 runs RR and JSQ only.
- E11 is now the scale-up vs scale-out study: one GPU, TP=2, DP=2 with RR and with JSQ, on long documents and variable-length chat.
  Matrix total: 16.1 GPU-h.

## 2026-11-22 (night): A4 statistics and A5 fleet planner
- **A4 (`capbench/stats.py`):** capacity-under-SLO now carries a 95% CI from a two-level bootstrap (resample repeats,
  then requests in each level's window), with censoring flagged (">= N" when the SLO never broke). Comparisons report
  ratio + bootstrap CI + Hedges' g + Welch p together; `repeats_needed(cv, half_width)` turns measured noise into a repeat count.
  - Laptop: median throughput CV 13.5% (L3) → 10 repeats for a ±10% CI. The laptop resolves ~25% effects only; the T4 CV comes from E0.
  - Caveat: with n = 2 the between-repeat bootstrap sees only two values and is too narrow. Headline claims need n ≥ 3.
- **A5 (`scripts/plan_fleet.py`):** users per GPU by bisection on the simulator with a chat/document mix and exponential
  think time, then GPUs = ceil(active users / users per GPU), cost at an assumed $0.35/T4-hour.
  - Base case (10% active at peak, 30 s think, 20% document Q&A, half the documents shared, strict SLO): 134 users per T4;
    1,000 employees fit on 1 T4, 5,000 need 4.
  - Sensitivity for 1,000 employees: document share 0 → 50% changes users/T4 from 576 to 47 (12×); document reuse 0 → 100%
    from 60 to 440; think time 10 → 60 s from 70 to 256; strict → relaxed from 134 to 328. **The workload mix, not headcount
    or the SLO, decides the fleet.**
  - Caveat: the chat-only point (576 users ≈ 17 req/s) extrapolates past the highest measured load; T4 E2/E5 runs will check it.

## 2026-11-22 (night): laptop ladder, cross-hardware validation, and a corrected diagnosis
- **Cross-hardware validation (`scripts/validate_transfer.py`):** calibrated only on the laptop's microbenchmarks (L1: single-user
  TTFT sweep + decode batch sweep), frozen (`results/local_rtx3050ti/calibration_RTX3050TiLaptop.json`), then used to predict the
  held-out L3/L7 load tests: median |error| 12.6% throughput, 10.9% p50 latency, 18% TTFT. The method transfers across GPUs,
  vLLM versions (0.19 vs 0.33) and attention backends. The fitted attention share at 1,500 tokens is 9.5% on the laptop
  (FlashAttention) vs 56% on the T4. That is a third, independent line of evidence for H2, after the profiler and Fig. 7.
- **Ladder (L2, 0.5B, chat with 16–256-token answers):** capacity under p95 ≤ 10 s: HF serial 1.7 → HF static 2.4 →
  **+ our CUDA graphs 6.7** → vLLM ≥ 16 users. Throughput at 16 users vs serial: static 6.9×, vLLM 39.6×.
- **Correction (wrong diagnosis, now fixed):** at 16 users the graph server was *slower* than eager (TPOT 48 vs 37 ms).
  I first blamed attention over-reading a 2,048-token static cache. A controlled re-test disagreed: with every cache in
  VRAM, doubling the cache length costs only ~8% per step at B = 16 (10.6 vs 9.8 ms). The large slowdowns (94–104 ms per step)
  appear only when the 2,048-length slots are allocated as well: 3,750 of 4,096 MiB before any request. On WSL the NVIDIA driver's
  *system memory fallback* then silently places GPU allocations in host RAM. So the cause is **memory oversubscription on a 4 GB laptop
  GPU**, not attention physics.
  - Fixes: length-bucketed static caches (each batch uses the smallest of 512/1,024/2,048 that fits; this saves the ~8% and
    a lot of memory) and a `--cache-lengths` flag; laptop runs use 512/1,024. With caches in VRAM, graphs are **2.8–3.4× faster than
    eager at every batch size 1–16** (8.5–9.8 ms per step). Tokens are still 100% identical to the reference. The superseded run is
    kept in `runs_superseded_L2_hf-static16-graphs_2048cache/`.
  - On the T4 (15 GB) the 1.5B model plus all caches is ~7–8 GB, so this does not arise; E2 there uses the defaults.
  - Lesson: a plausible physical story can be wrong. Isolate one variable at a time before writing it down, and log memory
    alongside time.
- **Re-run with fitted caches (512/1,024, all in VRAM):** at 16 users our graph server gives 3.28 req/s vs 1.73 for eager static
  batching (1.9×) and 0.25 for serial (13.1×, p = 0.01); TPOT 20 vs 37 ms. p95 ≤ 10 s capacity rises from 2.4 to ≥ 16 users.
  At 1 user the graph server's TPOT (9.5 ms) is within 15% of vLLM's (8.3 ms): launch overhead was nearly the whole gap.
  The remaining gap at 16 users (3× throughput, 70× TTFT: 4.5 s vs 0.07 s) is static batching's head-of-line blocking,
  which only continuous batching removes. **The ladder now separates the two optimisations: graphs fix launch overhead;
  continuous batching fixes head-of-line blocking.**

## 2026-11-22 (evening): deeper work D1 (scaling) and D2 (energy)
- **D2, energy (`capbench/energy.py`), first readings:**
  - T4 + vLLM, chat: 1.06 J per output token at 1 user, 0.28 J at 4 users. Batching is 3.8× more energy-efficient.
    Even one user drives the T4 to its 70 W cap (100% of samples power-capped), at only 1,020 MHz SM clock.
  - T4 + HF serial: 65 W at 56% utilisation and 1,589 MHz: the GPU idles between Python launches yet still burns power;
    2.0 J per token, twice vLLM's single-user cost.
  - **Under load the T4 is power-capped, not thermally limited:** median 68 W of 70 W, SM clock 1,350 MHz vs 1,590 max,
    software power-cap throttle in 42% of all samples and 100% while vLLM runs. Part of the "23% of peak" for prefill GEMMs is
    simply the clock the 70 W cap allows (1,350/1,590 = 85%).
  - Laptop: our CUDA graphs raise GPU power 25 → 64 W (the GPU stops idling between launches) yet improve tokens per
    joule 1.2 → 1.6 at 1 user, because the work finishes ~3× sooner. vLLM reaches 21 tokens/J at 16 users vs 1.2 for HF serial.
- **D1, scaling:** E11 extended (level 1; doubled-load levels for weak scaling); scaling module and script; TP communication
  model in specs. Its prediction (TP prefill 1.74–1.86×) contradicts H11's guess (< 1.6×) and is frozen in PROTOCOL.md before the data.
  Tested end to end on synthetic E11 data with known answers (19 tests pass).

## 2026-11-22 (late evening): D4, our own continuous batching
- **`servers/continuous_batcher.py`:** iteration-level scheduling on one static KV cache (S slots × L columns). All active
  sequences write at one shared column c, so every decode step keeps fixed shapes and replays as a CUDA graph. A new
  prompt is prefilled alone (dynamic cache) and its K/V copied into its slot just before c; per-slot masks hide old
  occupants; per-sequence position_ids keep RoPE correct; when c hits L, all windows are compacted in one copy per layer.
  Long prompts that do not fit before c trigger an early compaction (`make_room`). Server mode: `--batching continuous`.
- **Correctness:** 8 requests joining at different iterations, early finishers' slots reused, a compaction mid-flight:
  100% of tokens identical to decoding each request alone, eager and graph, on Transformers 5.24 and 4.57.
- **Bug found on the way:** Transformers 5.x ignores `cache_position` in `forward` (it goes into **kwargs) and writes
  static-cache entries at each layer's own `cumulative_length` counter; 4.x does the opposite. The batcher sets both before
  each step (the counter is a device tensor, filled in place, so graph replay sees it). Same fix added to the graph decoder,
  which had only worked because its cache always filled from column 0.
- **Laptop, chat, 16 users (Transformers 5.24 stack):** our continuous batching gives 5.8 req/s vs 3.3 for static+graphs
  and 9.9 for vLLM; **p95 TTFT 0.084 s vs 4.5 s static (54×), close to vLLM's 0.067 s**: head-of-line blocking is gone.
  The remaining throughput gap is attention over the whole static window (every slot × all L columns every step), which
  vLLM's paged KV avoids; that is also why its single-user step (15.9 ms) is slower than the right-sized graph decoder (9.5 ms).
- **Version sensitivity (measured, unexplained in detail):** the same batcher step costs 15.1 ms on Transformers 5.24 /
  PyTorch 2.14 but 48.4 ms on 4.57 / 2.10 (30 ms at L = 1,024). It scales with cache length, so it is the attention path chosen
  for a masked static cache. The ladder's HF rungs were first run under 4.57 by accident (the vLLM venv's `python`). They are
  re-run on the 5.24 stack (closest to Kaggle's 5.20), and the 4.57 runs are kept in `runs_superseded_transformers457/`.

## 2026-11-22 (late evening): D5, closed-form capacity by exact MVA
- **`capbench/mva.py`:** closed system = delay centre (think time + client overhead) + one load-dependent GPU with
  mu(j) = j / (j·D_prefill + OSL·t_step(j)) from the calibrated per-iteration cost model; exact load-dependent MVA
  (Reiser–Lavenberg) gives X(N) and mean R(N) for N = 1..80 in 2 ms (the simulator takes seconds).
- **Validation (`scripts/mva_validation.py`, Table t12):** laptop L3 runs, true mean latency from per-request logs: MVA
  throughput 9.7% / mean latency 9.1% median abs. error, vs 10.8% throughput for the simulator: the formula is as good as the
  simulator for means. T4 legacy runs: MVA 9.3% vs simulator 5.3% on throughput. The simulator's legacy mode reproduces the old
  harness's ramp-up and drain, which no steady-state formula can. Comparing MVA means with legacy p50s inflates latency
  error for skewed short-chat runs (30–40%); on clean data with means it is 9%.
- Use: MVA for fast what-if sweeps and the viva ("capacity = f(D_prefill, t_step)"); the simulator when percentiles (p95 SLOs) matter.
- The new harness now also records mean latency per level (`lat_mean`).
- **Ladder re-run on the Transformers 5.24 stack (supersedes the ladder numbers above, which came from 4.57):** at 16 users,
  static 1.85 → **+ our graphs 5.55 req/s (3.0×; TPOT 33.8 → 11.9 ms)** → + our continuous batching 6.02 req/s with **p95 TTFT
  2.59 → 0.08 s (32×)** → vLLM 9.9 req/s, 0.07 s. p95 ≤ 10 s capacity: serial 1.8, static 2.8, both of ours ≥ 16.
  On the right stack, graphs alone triple throughput (the earlier "1.9×" was 4.57's slow masked attention). Continuous batching
  is about latency, not throughput; the last 1.6× is paged attention. Report §VI updated.

## 2026-11-22 (evening): NVIDIA AIPerf as an independent harness (cross-check)
- **Integration:** `capbench/aiperf_adapter.py` converts AIPerf's per-request `profile_export.jsonl` (start/end ns, TTFT, request
  latency, inter-chunk latencies, ISL/OSL, errors) into our requests.jsonl; `scripts/aiperf_run.py` is a drop-in for
  `capbench.loadgen` (one `aiperf profile` per level, our GPU/vLLM telemetry alongside); run_matrix takes `"harness": "aiperf"`.
  AIPerf 0.14.0 lives in its own venv (locally `~/venvs/aiperf`, on Kaggle `/kaggle/aiperf_env`).
- **Laptop cross-check (vLLM 0.19, 0.5B, chat, 64-token answers):** at 8 users ours 13.4 req/s, TPOT 9.0 ms, p50 0.611 s;
  AIPerf defaults 9.2 req/s, TPOT 11.0 ms, p50 0.739 s. Diagnosis, one variable at a time:
  1. First AIPerf run at 8 users: p95 TTFT 8.6 s. That was vLLM's one-time cold start for a new batch shape; AIPerf's 5 s warm-up
     ended with the warm-up requests still in flight. On a warm server: 0.073 s.
  2. Not CPU contention: AIPerf's timing manager does use ~36% of a CPU, but pinning vLLM to core 0 and the load generator to
     core 1 changed nothing; 1 worker / 1 record processor changed nothing.
  3. **Sampling:** AIPerf does not set temperature, so vLLM samples at its default 1.0; our harness decodes greedily. With
     `temperature:0` AIPerf's TPOT drops 11.0 → 9.9 ms (ours 9.0) and p50 0.739 → 0.663 s (ours 0.611). The wrapper now always
     sends temperature 0.
  4. **Closed-loop drive:** Little's law gives AIPerf only 7.3 requests in flight at concurrency 8 (ours 8.06), so its throughput
     reads ~25% lower. Per-request metrics agree within ~10%; throughput comparisons must use Little's law.
- Lesson for the report: two independent harnesses agree on per-request latency once request semantics match. "Benchmark X says
  Y req/s" is meaningless without the sampling settings and the achieved concurrency. E0 on the T4 now carries native vs AIPerf configs.

## 2026-11-22 (night): F1, testing the fleet planner on real mixed traffic
- Load generator: `--mix chat-varlen:0.8,doc1500-reuse50:0.2` (per-request class drawn reproducibly; class tag logged).
- Design change before any data: with 10 s think time and ≤ 128 users the frozen prediction was "≥ 128 users" for every mix
  on the laptop, which cannot discriminate, so that prediction was discarded (never committed) and the design moved to
  2 s think time and 16–256 users. Frozen prediction (`results/predictions/frozen_20261122T180510_planner_mix_laptop.csv`):
  strict-SLO capacity ≥ 256 / ~200 / ~112 users at 0 / 20 / 50% documents.

## 2026-11-22 (night): F2, tail-latency anatomy (T4, session 1 data)
- `capbench/anatomy.py`: latency = TTFT + steady decode + stalls (gaps above 3× the request's own median gap),
  from each request's token timestamps; `scripts/tail_anatomy.py` → t16, f12.
- **Same document, cache OFF, 32 users: p95 26.6 s = 3.1 s first token + 10.3 s steady + 13.2 s stalls (~23 stalls per
  request).** Half the tail is decode paused behind other users' prefill. Cache ON: stalls 0.01 s, p95 7.9 s. This measures
  per request the mechanism behind "prefix caching also improves per-token time".
- Unique documents, 8 users: stalls 2.5 s of a 8.1 s tail (31%). Chat, 32 users: no stalls; the chat tail is longer
  answers (16–256 tokens), not interruptions. What makes p95 depends on the workload.
- E4 (chunked-prefill budget) cases are wired in and fill in when session 2 lands; prediction: smaller budgets → fewer, shorter stalls.

## 2026-11-22 (night): F1 result: the planner's direction holds, its magnitude does not (laptop)
- L14 ran (3 mixes × 16–256 users, think 2 s, 1 rep, vLLM 0.19, 0.5B). Strict-SLO capacity, measured vs frozen prediction:
  **0% docs 96 vs ≥ 256; 20% docs 80 vs 200; 50% docs 65 vs 112** (relaxed: 140 / 126 / 103 vs ≥ 256 / ≥ 256 / 199).
  The ordering holds (more documents → fewer users), but the planner is optimistic by 1.7–2.7× and the document effect is
  weaker than predicted (measured 96 → 65, predicted ≥ 256 → 112). Prediction falsified as registered.
- Per level, the model is right at 16 users (req/s within 1–7%, TPOT within 15%) and diverges from 64 users on:
  measured throughput **falls** with load (chat: 12.2 req/s at 64 → 9.3 at 128 → 2.8 at 256) while TPOT rises to 331 ms
  (predicted 22 ms). A closed-loop system whose throughput falls with load is thrashing, so I looked for the resource.
- Not KV memory: 147k-token KV cache, at most 20% used, no preemptions; vLLM reports 250 running and 0 waiting at 256 users.
  Not the GPU: "utilisation" stays at 100%, but power falls from 65 W to 39 W as throughput collapses, so the GPU waits.
- **Bare engine test** (`scripts/offline_decode.py`, same model and memory setting, no HTTP, no client): batch 256 decodes at
  6,900–7,700 tokens/s, 33–37 ms per step (planner: 22 ms). The served run at the same 250 running requests produced
  ~500 tokens/s. **About 15× is lost in the serving frontend**: vLLM's API server (HTTP, detokenisation, one SSE event per token
  per stream) and our async load generator, together on 4 CPU cores. The planner models only the GPU engine, so it is right
  where the engine is the bottleneck (≤ 32 users here) and optimistic beyond.
- Consequences: (1) the planner needs a frontend term: a per-streamed-token CPU cost that caps total tokens/s (here
  ~1.6k tokens/s at its peak, and it degrades past that as the event loop thrashes); (2) the T4 VM also has 4 vCPUs, so E14
  on the T4 must log client and server CPU; (3) a true capacity test needs the client on a different machine.
  Caveat: client and API server share the CPU here, so this run cannot say how the 15× splits between them.

## 2026-11-23 (early): Kaggle session 2 results (T4, 78 runs, 72 ok)
- **AIPerf runs all failed (6/6):** Kaggle's Python has no ensurepip, so `python -m venv` failed and `aiperf` was never
  installed (`FileNotFoundError: 'aiperf'`). The install step's `| tail` hid the exit code. Fixed: virtualenv (bundles pip),
  success judged by the binary existing. The E0 native/AIPerf T4 cross-check moves to session 3.
- **Blind predictions** (`scripts/score_predictions.py`, t17; blind = every repeat started after the commit of
  `frozen_20261122T180211_*`): over 49 config-levels, median error is 6–8% throughput, 5–14% p95 latency, 8–11% TPOT, and
  17–30% p95 TTFT. The queueing tail of TTFT is the weak spot.
- **E3 / H4 holds:** at 32 users 0.95 / 2.06 / 3.27 / 4.27 req/s at reuse 0 / 50 / 90 / 100%; X(0.5) is closer to X(0).
  Control: caching ON with no reuse = caching OFF within 2%.
- **E4 / H6 falsified as registered:** budget 8192 → 512 at 16 users: p95 TTFT 5.0 → 2.6 s, throughput −8% (spread across
  budgets up to 16% > 10% threshold), mean TPOT 49 → 61 ms. Tail anatomy: 2.5 → 28 stalls per tail request, same total
  (3.3 → 2.8 s). The budget moves waiting from before the first token to between tokens.
- **E7:** vLLM eager vs graphs: −42% / −50% / −31% throughput at 1 / 8 / 32 users; single-user TPOT 18.8 → 31.8 ms.
- **E13 / H13:** FlexAttention TTFT(1900) 0.79 vs Triton 0.89 s (−11%, outside CIs) but decode 1.7–3× slower
  (141 vs 47 ms TPOT at 8 users); long-document throughput −2.8×.
- **E2 / H12 partly falsified:** our graphs cut single-user TPOT 28.6 → 20.8 ms on chat (1.37×; registered ≥ 2×, falsified
  below 1.3×) and 1.10× on docs. Roofline: the 1.5B weight stream t_w = 17.5 ms bounds the gain at 1.64×; the 0.5B micro
  (2.0–2.6×) had a much smaller t_w. Our graph server at 1 user (20.8 ms) beats vLLM (22.7 ms).
- **Surprise: our continuous batcher on the T4 is 89 ms/token even at 1 user** (laptop 0.5B: it beat static batching).
  It always decodes all 16 slots across the full 2,048-column static cache. Hypothesis: full-width masked attention
  dominates the step on Turing for the 1.5B model. The T4 graph check points the same way (0.5B, B=16: 25 ms at 1,024 columns
  vs 18 ms at 512). Frozen test for session 3: `hf-cb16-graphs-chat-L512` (same server, 512-column cache) should bring
  single-user TPOT below 35 ms; if it stays above 60 ms, the hypothesis is wrong.

## 2026-11-23 (early): session 3 frozen and launched
- Simulator gained an open-loop mode (`simulate_open_loop`: Poisson, gamma with CV, constant arrivals over the harness's
  warm-up + measure window; throughput = completions in the window, latency over requests sent in it). freeze_predictions
  now reads `--max-num-seqs` and `--mode open` (mean of 5 arrival seeds).
- Frozen before the run: `frozen_20261123T010543_E5_max_num_seqs_E6_quantisation_E8_open_loop.csv`. Notable claims:
  E5 seqs8 caps chat at 3.4 req/s, seqs32 at 11.4, seqs128 = seqs256 (never binds at ≤ 128 users); E8 Poisson
  throughput peaks near 1.5 req/s and then *collapses* (0.45 at 2.5, 0.10 at 3 req/s) because the model admits every
  arrival and they all decode slowly together. The simulator has no KV-capacity limit, so the real engine may cap
  admission earlier and degrade less; that is a known model limit, written down before the data.
- Kaggle runner: E6 quality check automated (`quality_t4`: FP16 reference then AWQ on GPU 0). Session 3 slice: E5, E6,
  E8, E0 aiperf-* (compared with session 2's native twins; cross-session CV 2–3%), E2 hf-cb16-graphs-chat-L512.

## 2026-11-23 (early): session 4 prepared while session 3 runs
- **CPU telemetry** (`telemetry.CpuSampler`, cpu.csv every 0.5 s): whole-machine total, busiest core, the server's process
  tree (run_matrix passes `--server-pid`) and the load generator's tree, in percent of one core; `analyze_runs` writes
  `<exp>_cpu` tables. Motivation: F1's diagnosis (front-end CPU saturation) was inferred, not measured.
- **H10 tooling** (`model.scale_to_model`): carries the T4 1.5B calibration to 0.5B / 3B by weight bytes (t_w),
  non-embedding parameters (c1), layers × query width (c2) and KV bytes per token (b1). Chosen before any E9 data; support:
  both existing calibrations stream weights at ~1.8× the roofline floor (1.81 T4/1.5B, 1.87 laptop/0.5B). Expected weak
  spot: c1 for 0.5B (smaller GEMMs reach a lower fraction of peak), so 0.5B prefill is likely predicted optimistic.
- Frozen: `frozen_20261123T*_E9_model_size_E10_kv_dtype_E11_two_gpus.csv` (E9 via scaling; E10 and TP/DP not modelled
  there, the TP prediction stands in PROTOCOL.md) and `frozen_20261123T011227_planner_mix_t4.csv` (E14; strict capacity
  197 / 56 / 19 users at 0 / 20 / 50% documents).
- Expectation written before the data: E14's 0% case needs ~20 req/s × 136 tokens ≈ 3,000 streamed tokens/s; the laptop
  front end capped near 1,600. If the T4 VM's front end is similar, the GPU-only planner over-predicts the chat-heavy mixes
  again and the CPU log will show it.
- New experiment E14_planner_mix (2 repeats, 8–256 users, think 2 s).

## 2026-11-23 (night): step 2, the planner's CPU front end, and what actually limits served chat
- **Front-end term** (simulator `frontend_per_seq_s`, `frontend_per_seq2_s`; iteration = max(GPU, k1·n + k2·n²)), fitted by
  `scripts/fit_frontend.py` on L14 doc0's engine counters: k1 = 0.32 ms, k2 = 5.9 µs; CPU takes over at 23 streams;
  log error 1.57 → 0.16 (f13). Post hoc on L14's held-out mixes: strict 86 / 81 / 74 vs measured 96 / 80 / 65.
- **Blind test L15** (10 / 35% documents, think 1 s; both variants frozen in 1511a32): 35% → predicted 69, measured 69;
  10% → predicted 74, measured 131 (GPU-only: 253 / 131). Half a pass. The CPU cost is not a function of n alone.
- **First CPU log** (L15): load generator 4–18% of one core; vLLM's process tree ~200% from the lowest load (two
  busy-polling processes); the busiest core climbs 77 → 98% while the machine stays below 260 / 400%. One saturated
  single-threaded process, not total CPU.
- **One variable at a time** (t18, `scripts/frontend_diagnosis.py`), chat only, 0.5B:
  - L14b, quiet machine: iteration at ~105 streams 81 → 72 ms. Contention from my own work during L14 explains only 10–20%.
  - L14c, `--api-server-count 2`: within 4% of L14b at every level. Not the API server.
  - py-spy on the engine process at 256 users (server launched under py-spy, since ptrace_scope = 1): **73% of the engine
    loop in `InputBatch.update_async_output_token_ids`**, which only runs when sampling needs output-token histories.
    The server log says why: vLLM applies Qwen's `generation_config.json` by default, so **every served request carried
    repetition_penalty 1.1** (temperature/top-k/top-p are moot because we send temperature 0).
  - L14d, `--generation-config vllm`: 256 users 3.1 → 10.5 req/s (3.4×), iteration 466 → 171 ms; 128 users 1.3×.
    Registered "≥ 1.5× at 128–256": met at 256, not at 128. A residual 3–5× over the bare engine remains above
    ~100 streams; unexplained.
- **Consequences:** (1) every vLLM number in this project (T4 sessions 1–3 too) includes the inherited penalty, which is
  what a default deployment does and is constant across vLLM configs; HF servers apply none, so vLLM-over-HF gaps are
  if anything understated. Both stated in the report. (2) E14 gains `doc0-nopenalty` so the T4 shows the same split.
  (3) The planner on a small host should report a bracket (GPU-only bound to CPU-limited curve) and say "measure
  the front end on the target machine"; the quadratic fit is a description, not a mechanism.
- `scripts/rebuild_all.sh` regenerates every table and figure (≈ 7 min) and builds the PDF; it deliberately does
  not re-run validate_transfer.py (which rewrites the frozen calibration).

## 2026-11-23: course-driven enhancements G3 and G4 (Week 12 ceilings; Weeks 9–11 alpha-beta)
- Plan G1–G8 mapped lecture concepts to project evidence (USL/Karp-Flatt, MFU/MBU, ceilings below the roof,
  Hockney alpha-beta, Nsight timeline patterns, CPU affinity, overlap model, concept map).
- **G3 `scripts/ceilings.py` + `scripts/roofline_ceilings.py` (t19, f14).** Laptop measured ceilings: FP16 GEMM
  **17.7 TFLOP/s (datasheet value we assumed: 15.2)**, DRAM 177 (copy) / 183 (read) GB/s of 192. Our assumed GeForce
  peak was too low (boost clock above the rated 1.485 GHz), so prefill is 55% of the assumed peak but 47% of the
  measured one; decode weight streaming 53% / 56%. Odd-size GEMMs (4095, 4097) are 8% slower than 4096 or 4160:
  the lecture's tile / wave quantisation. The model's decode GEMM (batch x 896 @ 896 x 4864) climbs the bandwidth
  slope and meets the compute roof only at batch 256–512: the batch-size lever, measured. Specs are NOT changed
  (frozen predictions use the calibration, not the peak); the measured ceiling is reported alongside.
- **G4 `scripts/allreduce_bench.py`**: NCCL all-reduce 2 KiB–64 MiB on all visible GPUs, CUDA-event medians, fits
  the ring model t = 2(p−1)α + 2(p−1)/p · n/β (fit verified on synthetic data: exact recovery). Runs in session 4 as
  `X_allreduce` (with and without P2P, plus `nvidia-smi topo -m`); `scaling_analysis.py` then adds a
  "pcie_measured" link next to the assumed ones (per-step α converted to per-all-reduce latency 2(p−1)α).
  The frozen TP prediction stays as registered; the measured-link version is a second, labelled prediction.
- Session 4 launch list: E9_model_size E10_kv_dtype E11_two_gpus E12_profile E14_planner_mix X_ceilings X_allreduce.

## 2026-11-23: G1 (USL, Karp-Flatt) and G2 (MFU / MBU) on existing data
- **G1** `capbench/usl.py` (fit verified on synthetic data incl. N*), `scripts/usl_analysis.py` (t20, t20b, f15). Serial HF:
  σ = 1.00, Karp-Flatt flat 1.0 (pure serial). Prefix reuse: σ 0.22 → 0.07, N* 14 → 67 users (repeated prefill is
  the contended resource). vLLM unique docs: Karp-Flatt rises 0.08 → 0.23 (overhead grows with N: prefill stalls).
  Penalty off: κ ÷3 (3.7e-4 → 1.2e-4), N* 52 → 91 (the penalty is a coherency cost), but penalty-on curves fit
  poorly (26%): the collapse is steeper than N². Laptop curves fit λ (no N = 1; think time 2 s).
- **G2** `scripts/utilisation.py` (t21, f16), from vLLM counters per window: MFU (2·N_nonemb·(computed prompt +
  generated)/s, attention excluded) never above 8% on the T4; MBU 44–60% for chat decode at low load; unique
  docs MBU 46 → 8% as prefill takes over. Laptop at high load: MBU 67 → 4% and MFU peaks at 12% then falls,
  i.e. neither roof is approached while throughput falls: an independent confirmation that the limit is off-GPU.
- Report: new "Reading the results through the course's performance models" (ceilings, MFU/MBU, USL); 12 pages.

## 2026-11-23: G5 timeline patterns, and a CORRECTION to the F1 diagnosis
- **G5** `scripts/timeline_patterns.py` (Kineto traces parsed into the course's timeline patterns; nsys is not
  installed and Ubuntu's 2021 package is too old). Our decoder, 0.5B batch 1: eager 1,260 launches per step, GPU
  busy 18%, median gap 17 µs (launch-bound pattern); graph replay of the same 1,260 kernels: 29 launch calls,
  GPU busy 89%, gaps only at the step-boundary host sync (f17, 2 ms zoom).
  `scripts/profile_served.sh` traces vLLM serving N users (--profiler-config torch, /start_profile).
- **Correction.** The vLLM trace at 256 users (penalty on) shows the GPU 99.7% busy, not waiting, with
  element-wise penalty kernels taking 20–58 ms per call; the same `gt` over [256 × 151,937] int64 takes 2.05 ms
  on an empty GPU (28×). The decisive test removed the front end entirely: **offline engine + repetition
  penalty 1.1: batch 128 → 29 ms/step, batch 256 → 345 ms/step (37 ms without the penalty)**, with device memory
  at 3,944 of 4,096 MiB. The cliff is in the GPU engine. Device memory reads ~3.92 GB at every load level in
  every run (vLLM pool + CUDA graphs + context + display); a smaller vLLM pool (0.60, 0.45) did not lower the
  peak because the allocator fills the headroom with sampling/penalty temporaries (n × vocab per step).
  Most consistent explanation: the Windows/WSL driver's system-memory fallback backs allocations beyond VRAM
  with host RAM, so kernels touching spilled temporaries run at PCIe speed (busy but starved GPU, falling power,
  engine thread spinning in synchronize, hence one core at 98%). Not directly proven (WSL exposes no spill
  counters); a direct test is to set "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" in the NVIDIA
  Control Panel (expect an OOM instead of the slowdown).
- What stands: the inherited penalty finding (3.4× at 256 users), the quiet / API-server null results, the
  F1 falsification, the planner-term blind scores. What changes: the mechanism (memory spill in the GPU engine,
  not CPU front-end saturation); the planner term is renamed a "serving-path term" (a description, not a
  mechanism); the MFU/MBU reading ("off-GPU") is corrected to "busy but starved kernels". Without the
  penalty a smaller residual (3–5× over offline above ~100 streams) is still unattributed.
- Report rewritten accordingly (the wrong first reading is kept as part of the method). E14 on the Linux T4
  (15 GB, no WSL) is now also a test of the spill explanation: no cliff expected there.
- **Spill demonstrated directly** (`scripts/spill_test.py`, results/local_rtx3050ti/spill_test.json): the 4 GiB card
  accepted 7.24 GiB of [256 × vocab] int64 allocations (sysmem fallback active, no OOM); `gt` on a tensor allocated
  after VRAM was full took 48.3 ms vs 2.0 ms in VRAM (24×), the same order as the 58 ms seen inside the server.
  The mechanism is now shown, not only inferred. Session 4 runs it on the T4s as `X_spill` (expect OOM: control).

## 2026-11-23: L-series learning plan; L2 Kingman predictions frozen before E8 lands
- Learning plan L1–L8 (fused Triton penalty kernel, Kingman, CPU/OpenMP scaling, MPI ring all-reduce by hand,
  pinned memory and overlap, number formats vs hardware, IO-aware attention, speculative decoding). Each entry
  is written as expectation → measurement → lesson.
- **L2 expectation** (`scripts/kingman.py`, frozen_20261123T115103_kingman_E8.csv, committed before E8 is fetched):
  the T4 serving doc1500-reuse50 as one queue; μ = 2.24 req/s (E3 USL X_max; 2.06 as the low bound);
  service time bimodal (cached 0.04 s / unique 0.57 s) → cs² = 0.76. Kingman: Poisson waits 0.11 / 0.32 / 0.80 /
  3.3 s at 0.5 / 1 / 1.5 / 2 req/s; gamma CV 3 waits 5.5× longer at equal load ((9 + 0.76)/(1 + 0.76)).
  Caveats written down now: (a) a batching engine is not a single server, so Kingman's s is an effective
  service time; (b) gamma with shape 1/9 delivers a few huge bursts, so a 60 s window has high variance;
  (c) at ρ ≥ 1 the measured wait depends on the window length, not on any steady state.

## 2026-11-23: L1, a sparse fused penalty kernel (kernel fusion + memory wall, Triton)
- **Expected:** vLLM's penalty code is memory-bound and allocation-heavy because it materialises dense
  [n × 151,936] histograms and runs several element-wise passes; only the ~n × 300 tokens actually seen matter.
- **Built** `kernels/sparse_penalty.py`: per row, sort prompt+output tokens, keep first occurrences, count output
  occurrences by searchsorted; one Triton program per row gathers those logits, applies repetition (÷p if > 0,
  ×p otherwise), frequency and presence, scatters back (unique indices → race-free). Torch fallback for CPU.
- **Measured** (`scripts/penalty_bench.py`, laptop): identical to vLLM within 1.9e-6 (same 47,170 logits changed
  at n = 256). Time 18.3 → 0.32 ms at n = 256 (56×), 36.2 → 0.65 ms at 512; extra memory 858 → 5.3 MB at 256 (160×),
  1.7 GB → 11 MB at 512. End to end (`scripts/penalty_equivalence.py`): 32/32 sequences, 3,072/3,072 tokens
  identical with repetition 1.1, frequency 0.2, presence 0.3. **Offline engine, penalty 1.1, our kernel: batch
  256 = 35.4 ms/step** (vLLM's dense code: 345 ms; no penalty: 37 ms). The cliff is gone; the penalty is free.
- **Lesson:** the bottleneck was a data-structure choice (dense histogram over the vocabulary) that turns an
  O(tokens) job into O(vocabulary) memory traffic and allocation; on a small GPU the allocation, not the FLOPs,
  is what hurts (spill). Fusion removes the intermediate tensors; sparsity removes the work.
- **L1 served (L14e, registered before the run):** penalty on + sparse kernel injected into the engine process
  (`kernels/site/sitecustomize.py`, active only with LLMCAP_SPARSE_PENALTY=1): 256 users 3.08 → 9.32 req/s
  (no-penalty server 10.48; registered "within 15%": met, 11% below), iteration at ~250 streams 466 → 194 ms
  (registered ≤ 171: missed by 13%); 16–64 users "unchanged within 10%": missed upward (64 users 13.75 → 18.97;
  1 repeat). The served-vs-offline residual without any penalty (54–194 ms vs 18–35 ms) remains open.

## 2026-11-23: L6 number formats, L5 PCIe and overlap (laptop; T4 halves in session 4)
- **L6 expected:** tensor cores 8–16× over FP32 (lecture). **Measured** (laptop, 4096³): FP16 17.3, BF16 17.3,
  TF32 8.7, FP32 4.5 TFLOP/s → 3.9×. **Lesson:** GeForce Ampere tensor cores run FP16 with FP32 accumulate at half
  rate, so consumer parts gain less; the 8–16× is a datacentre figure. Also: the same FP16 GEMM read 14.6 and
  17.3 TFLOP/s in one run (clock ramp), so ceilings are maxima over repeats. T4 (no BF16/TF32 tensor cores) in X_ceilings.
- **L5 expected:** pinned memory roughly doubles copy bandwidth; overlap hides the shorter operation. **Measured:**
  PCIe 6.6 GB/s both ways; pinned helps only small copies (1 MiB 4.1 → 6.5 GB/s; 512 MiB 6.57 vs 6.68), so WSL's
  pin_memory=False costs little for large transfers; a 40 ms copy and a 42 ms GEMM on two streams take 44 ms
  instead of 81 (92% overlap). **Cross-check:** the spilled `gt` (~350 MB in 48 ms = 7.3 GB/s) ran at PCIe speed,
  closing the spill argument quantitatively. T4 half in session 4 (`X_pcie`).
- Session 4 launch list: E9_model_size E10_kv_dtype E11_two_gpus E12_profile E14_planner_mix X_ceilings
  X_allreduce X_spill X_pcie.
- **L7 IO-aware attention** (`scripts/attention_io.py`, laptop, 0.5B heads, causal, prediction printed beside
  each measurement): math kernel 1.4 / 5.2 / 18.8 / 75.8 ms and 50 / 151 / 575 / 2,240 MB at L = 512..4096 (×4 per
  doubling: L²); flash 0.09 → 2.08 ms with 0.9 → 7.6 MB (linear), 14.4 TFLOP/s = 81% of the measured ceiling;
  36× faster and 300× less memory at 4096. Prediction: flash within 20%; math under-predicted ~4× in time and 1.6×
  in memory (the unfused path moves more than the simple S/P accounting: mask, fp32 upcasts, copies). T4 in
  session 4 as `X_attention` (no flash on sm_75; efficient vs math). Launch list now adds X_attention after X_ceilings.

## 2026-11-23: L4, MPI by hand (Open MPI 5.0.11 from PyPI wheels in ~/venvs/mpi; no sudo needed)
- **Expected:** a hand-written ring all-reduce is correct but slower than the library; a send-before-receive
  exchange deadlocks above the eager limit.
- **Measured** (`scripts/mpi_ring.py`): ring (reduce-scatter + all-gather with Sendrecv) exact for p = 2, 4.
  MPI_Allreduce 10× faster on small messages (1.1 vs 12 µs; Python + per-step overhead), 1.5–5× on large. Ring
  fit: α 6.0 µs (p = 2), 4.2 µs (p = 4) per step; β 2.2 GB/s (p = 2) → 1.1 GB/s (p = 4): WSL exposes only
  2 physical cores × 2 hyperthreads of the Ryzen 9 5900HX, so 4 ranks contend. Deadlock sweep: completes up to
  3,968 B, hangs from 4,032 B; `ompi_info`: btl_sm_eager_limit = 4096 bytes including the header, so the switch
  to rendezvous is exactly where measured.
- **Unplanned lesson:** a bug (pickle-based `allreduce` with MAX on numpy arrays) raised on one rank only; the other
  rank waited in the collective forever. MPI has no fault tolerance by default; a failed rank hangs the job.
- Also learned on the way: `pgrep -f pattern` matches the shell running it when the pattern is in its own command
  line (killed my own loop twice); let `timeout` clean up instead.

## 2026-11-23: L3, the model on the CPU (threads, placement, CPU roofline)
- **Expected:** compute (GEMM, prefill) ~2× on two separate cores, little from SMT siblings; decode memory-bound
  near weight bytes / bandwidth and not scaling once DRAM is saturated.
- **Measured** (`scripts/cpu_scaling.py`, Qwen2.5-0.5B FP32, taskset-pinned processes): GEMM 100 → 149–170 → 223
  GFLOP/s (1, 2, 4 threads); read bandwidth 30 → 40 → 42 GB/s; prefill(256) 3.19 → 1.91–1.97 → 1.86 s (1.6–1.7×),
  Karp-Flatt 0.20–0.24 at 2 threads, 0.44 at 4 (overhead grows with p); decode 124 → 100–102 → 106 ms/token
  (≤ 1.24×; 4 threads worse than 2), about 2× the read-bandwidth floor (48–66 ms): per-operator dispatch overhead.
- **Surprises / lessons:** (1) my first decode "floor" was wrong twice: it doubled bytes and used a copy (read +
  write) test for a read-only workload; a read-only stream is the right ceiling. (2) "Same core" SMT pinning beat
  "separate cores" on GEMM in one run and not in the other: inside WSL2/Hyper-V (and any cloud VM, Kaggle included)
  the core topology is virtual and vCPUs float over host threads, so guest-side affinity is not host affinity.
  (3) CPU vs laptop GPU: prefill 85× (compute-peak ratio 80×), decode 12× (bandwidth 4.4× × bytes FP32/FP16 2× =
  8.8×): each phase follows its own roof on both processors.

## 2026-11-23 (afternoon): session 3 results (T4 x2 machine, 39/39 runs ok, 236 min); session 4 launched
- **E5 (cap on running requests):** seqs8 3.56 req/s (pred 3.38), seqs32 9.9 (pred 11.4), seqs128 = seqs256
  (pred: never binds at ≤ 128 users). The cap trades TTFT for TPOT: seqs8 at 128 users TPOT 17 ms, p95 TTFT 34 s.
- **E6 / H7 (AWQ INT4):** chat 1-user TPOT 20.8 → 8.2 ms (2.5×), 64 users 14.2 → 18.5 req/s; documents: strict
  1.7 → 1.6, relaxed 3.3 → 3.3 users (unchanged, as H7 says) but p95 ≤ 5 s 3.8 → 5.3 (+39%, fails as registered
  for that SLO: the decode half of a document request speeds up). Quality: perplexity 10.83 → 13.23 (+22%),
  greedy exact match 30%, token overlap 81%.
- **E8 / H9 (open loop):** Poisson saturates ~1.4 req/s then falls (0.84 at 2.5, 0.47 at 3): the admit-everyone
  collapse the frozen simulator predicted (milder than predicted: 0.45, 0.10). Bursty CV 3 knee earlier (~1.0 vs
  1.5 req/s): H9 holds. **L2 Kingman scored:** Poisson waits 0.12 / 0.22 / 0.50 / 0.97 s vs predicted 0.11 / 0.32 /
  0.80 / 3.28: right at light load, over-predicts as ρ grows (a batching engine serves faster as its queue grows:
  not one server; also μ = 2.24 from the closed loop is not the open-loop service rate). Bursty/Poisson waiting
  ratio measured ~4× (3.8, 3.9, 4.0; 12 at 1 req/s, noisy) vs predicted 5.5×: the variability law holds in shape.
- **L512 test:** cb batcher single-user TPOT 88.7 → 40.8 ms: between "confirms" (< 35) and "falsifies" (> 60).
  Cache width explains about half; the rest is decoding all 16 slots at any occupancy (fix: batch buckets).
- **E0 AIPerf on the T4:** chat TPOT within 4%, throughput −14% (in-flight effect). "Unique" documents: AIPerf's
  synthetic prompts share prefixes from its corpus → 45% prefix-cache hit rate (ours 1%) → +50% throughput.
  Synthetic "unique" prompts must be checked for accidental sharing.
- **Blind scores (t17) incl. session 3:** E5 throughput 9.8%, E6 6.1%, E8 20.6%; p95 TTFT 31–66%.
- Session 4 launched (kernel v8, T4 x2): E9 E10 E11 E12 E14 + X_ceilings X_spill X_pcie X_attention X_allreduce.

## 2026-11-23 (night): session 4 results (45/46 runs ok) and the T4 microbenchmarks
- `kaggle/fetch.py` now also copies every non-run result file it does not have (it had silently dropped the
  microbenchmarks and quality JSONs with its temp directory; session 3's quality numbers are recorded from its log).
- **E10:** vLLM FP8 KV cache did not start on Turing (no FP8 support). Recorded, not retried.
- **E9 / H10 holds:** blind model-size transfer (`scale_to_model`) MdAPE 7.0% throughput, 11% p95, 12% TPOT
  (threshold 25%). Single-user chat TPOT 5.9 / 21 / 52 ms for 0.5B / 1.5B / 3B.
- **E14 (planner on the T4, frozen GPU-only):** strict 163 / 46 / 14 users vs 197 / 56 / 19 predicted (17–34% high),
  relaxed within 4–11%; throughput rises to 19.9 req/s at 256 users with no collapse; doc0 with vs without
  penalty 17.1 vs 17.0 req/s at 128 users: **the penalty costs nothing on the T4** → confirms the laptop spill.
- **X_spill control:** T4 stops with OOM at 14.2 GiB; no fallback; kernel speed unchanged.
- **E11 / H11 holds, H14 holds:** TP single-request prefill 1.57× (H11 < 1.6 ✓; frozen model 1.74–1.86 ✗), decode
  1.84× (model 1.54–1.68, under-predicted). DP weak-scaling efficiency 0.95–1.03, saturated 1.9–2.1× (H11 ≥ 1.8 ✓);
  TP chat efficiency falls to 0.65 at 256 users. Chat p95 ≤ 10 s capacity: 1 GPU 95, TP 142, DP-RR 182, DP-JSQ 190;
  JSQ vs RR at p95 ≤ 5 s: 37 vs 30 users, CIs disjoint.
- **X_allreduce (G4):** ring fit α 47 µs/step, β 3.9 GB/s (4% error), identical with P2P disabled; topology PHB
  (through the host bridge). Measured link → model prefill 1.60× (measured 1.57 ✓), decode 1.25× (measured 1.84 ✗):
  vLLM uses its CUSTOM all-reduce inside CUDA graphs, so Python-level NCCL α is software latency it avoids.
  **Lesson:** β transfers from a microbenchmark, α depends on the software path.
- **X_ceilings (G3/L6):** T4 sustains 23.2 of 65 TFLOP/s (70 W power cap) and 273 of 320 GB/s; odd sizes −31%;
  BF16 2.4 TFLOP/s (no BF16 tensor cores), TF32 = FP32 4.0 (no TF32); tensor cores 5.7×. Served prefill = 69% of
  measured (25% of datasheet), decode streaming 65%; serving MFU 23% of measured.
- **X_pcie (L5):** pinned 11.5–12.9 GB/s vs pageable 3.9–7 (pinned matters on native Linux, unlike WSL); overlap 66%.
- **X_attention (L7):** no flash kernel on sm_75; efficient 4.3 ms vs math 57 ms at 4096 tokens (13×, 157× memory),
  12 TFLOP/s = 52% of measured ceiling.
- **E12 / H2 settled on the T4 (1.5B):** attention 10–12% of prefill at 1,536–2,000 tokens with the fused kernel, 51–57%
  unfused; the calibrated 55% tracks the unfused curve. The vLLM server trace failed (vLLM 0.33 needs
  --profiler-config); kernel_entry fixed.
- Report: every \pending filled; observations (1)–(10) and conclusion rewritten; abstract rewritten. 15 pages.

## 2026-11-24: M-series learning plan; M1 and M2 expectations (written before any measurement)
- Plan M1–M12 (course topics the project had not touched): coalescing/layout, kernel fusion, tiling/autotuning,
  speculative decoding, stragglers, INT8 GEMV, memory-latency table, OpenMP mechanics, vectorisation + gprof +
  cachegrind, MPI collectives/overlap, data-parallel training + critical batch size, ZeRO/FSDP memory.
- **M1 expectation (coalescing):** a warp's loads are served in 32-byte sectors. Reading fp32 with stride s
  elements, useful bandwidth ≈ BW(1) / min(s, 8): halves per doubling of s up to s = 8, then flat at 1/8.
  Paged KV gather (dim innermost, random physical blocks): once a contiguous run is ≥ 128 B (one head's
  64–128-dim fp16 vector already is), block size barely matters for bandwidth; very small blocks (1–2 tokens)
  lose some to index loads and DRAM row-buffer misses. Block size is chosen for fragmentation (≈ B/2 tokens wasted
  per sequence) and table size, not bandwidth.
- **M2 expectation (fusion):** HF's Qwen2 RMSNorm is ~7 element-wise kernels (fp32 upcast, pow, mean, +eps, rsqrt,
  mul, downcast, × weight), SiLU×up is 2. Fused: 1 each. At decode sizes (≤ 256 × 896 fp16 ≈ 0.5 MB) these are
  launch/latency-bound, not bandwidth-bound: fusion saves kernels, not bytes. Removing ~13 kernels per layer ×
  24 layers ≈ 312 of the step's 1,260 kernels. Predicted decode step speed-up: ~20–25% eager (each launch ~20 µs
  of gap), ~5–8% inside a CUDA graph (each removed kernel ~2 µs). At prefill sizes (2,048 × 4,864) the unfused
  chain is bandwidth-bound and fusion should approach the byte ratio (fp32 intermediates: ~6–10× fewer bytes).
- **M1 measured** (`scripts/coalescing.py`, laptop): stride s fp32 reads 177.6 / 88.6 / 45.8 / 23.0 / 22.9 / 22.5 GB/s at
  s = 1, 2, 4, 8, 16, 32 vs the 32-byte-sector prediction 177.6 / 88.8 / 44.4 / 22.2 (flat): exact. s = 64: 14.8 (below
  the plateau: each element also opens a new DRAM burst/row). A first run read a 4 GB array at s = 64 and measured
  1.9 GB/s: the WSL spill again; arrays now capped at 1 GiB. Paged KV gather (2 heads × 64 dims fp16, random blocks):
  74 / 125 / 167–170 GB/s for 1 / 2 / ≥ 4-token blocks. **Prediction partly wrong:** full bandwidth needs ~1 KB of
  contiguous data per block (4 tokens here), not 128 B; tiny blocks also make tiny programs (latency, index loads).
  vLLM's 16-token blocks (4 KB per layer here) sit on the plateau; above that, block size only buys fragmentation
  (B/2 tokens wasted per sequence on average).
- **M2 measured** (`kernels/fused_ops.py`, `scripts/fusion_bench.py`): fused outputs 99.97–100% bit-identical (rest
  1 fp16 ulp); greedy tokens identical over 32 steps at batch 1 and 16. Kernels per decode step 1,261 → 893 (−368;
  predicted −312: HF RMSNorm is 8 kernels). Eager step −10% (B = 1) / −17.5% (B = 16), below the predicted −20–25%:
  ~10 µs saved per kernel. Graph step −7.2% / −6.5% (predicted −5–8% ✓): ~1.7 µs per kernel. Prefill sizes (8,192 rows):
  RMSNorm 6.5× (1.57 → 0.24 ms; predicted byte ratio 6–10× ✓), SiLU×mul 1.64× (byte ratio 5/3 = 1.67 ✓, at 171 GB/s).
  **Surprise:** at decode sizes, a fused SiLU×mul called alone is slower (0.087 vs 0.073 ms): Triton's Python launcher
  costs more than one PyTorch launch. **Lesson:** fusion buys bytes at large sizes (exactly the byte ratio) and
  kernel count at small sizes, and the latter pays only where launches are free (inside a CUDA graph).

## 2026-11-24: M7–M9 expectations (independent CPU experiments; written before measurement)
Machine: WSL2 VM with 4 vCPUs (2 cores × SMT) of a Ryzen 9 5900HX (Zen 3): L1d 32 KB, L2 512 KB, L3 16 MB, AVX2 + FMA.
- **M7 (memory hierarchy, the W1–2 latency table):** a random pointer chase steps at ~1 ns in L1 (≤ 32 KB), ~3 ns in L2
  (≤ 512 KB), ~10–12 ns in L3 (≤ 16 MB) and ~80–110 ns in DRAM (VM overhead possible); steps at the three cache sizes.
  Sequential single-thread read bandwidth falls by level: L1 > 100 GB/s, DRAM ~20–30 GB/s (measured 30 earlier).
  Column-major traversal of a 4,096² double matrix ~8–15× slower than row-major (one 8-byte use per 64-byte line + TLB).
- **M8 (OpenMP):** triangular loop on 4 threads: schedule(static) ≈ 1.75× slower than ideal (last block gets 7/16 of the
  work); dynamic/guided ≈ ideal. False sharing: 4 threads incrementing adjacent counters several times slower than
  padded counters (less between SMT siblings, which share L1; the VM's virtual topology may blur this). Summing 10^8
  values: reduction ≈ ideal, atomic 10–50× slower, critical ~100× slower. Recursive tasks (fib 32): no cutoff slower
  than serial (task overhead), cutoff ~2× faster than serial on 2 cores. Reduction results differ in the last bits
  across thread counts (FP addition is not associative).
- **M9 (vectorisation, tiling, profilers):** saxpy in L1: -O3 -march=native (AVX2, 8 floats) 4–8× over -O2 scalar
  (GCC 11 does not vectorise at -O2); at 10^7 elements (memory-bound) only ~1.2×. A function whose pointers may alias
  vectorises only behind a runtime overlap check; `restrict` removes it. AoS vs SoA position update: SoA ~2–3× faster.
  GEMM n = 1,024: naive ijk ~1 GFLOP/s (strided B column), ikj ~10× better, cache-blocked + vectorised + 2 threads
  tens of GFLOP/s, MKL (numpy) ~150–200; cachegrind on n = 256: naive ijk has far more D1 misses than ikj/tiled.
  gprof attributes ~100% of time to the multiply function (nothing else to find; the lesson is reading the flat profile).
- **M7 measured** (`learning/cpu/memlat.c`, `run_m7.sh`): pointer-chase latency 0.9 ns (≤ 32 KB), 2.7–3.2 ns (64–256 KB),
  5.4 (512 KB), 10–13 ns (1–4 MB), then **66 ns already at 8 MB** and 107–180 ns beyond (rising with size). Predicted
  steps at 32 KB / 512 KB / 16 MB; the third step is at 8 MB: 8 MB of 4 KB pages = 2,048 pages = Zen 3's L2 TLB reach,
  so page walks, not L3 capacity, set the effective boundary. Bandwidth: the first scalar loop read 43 GB/s at every
  cache level (add-chain bound), the AVX2 single-accumulator loop 48 GB/s (vaddpd latency bound); with 16 accumulators:
  131 GB/s L1/L2, 107–111 L3, 23–27 DRAM. Row- vs column-major 4,096² doubles: 9.0× at -O2 (predicted 8–15×); at
  -O3 -ffast-math 1.0×: the compiler interchanged the loops once reassociation was allowed. A first version with a
  volatile accumulator gave 2.4× (both loops memory-op bound). **Lessons:** the instrument is often the bottleneck
  (latency chains, volatile, compiler rewrites); TLB reach is a level of the hierarchy.
- **M8 measured** (`omp.c`, 1–4 threads): triangular loop at 4 threads: static 252 ms, static-1 157, dynamic-16 166,
  guided 142 (static 1.8× slower than guided; predicted 1.75 ✓); scaling to 4 vCPUs 3.3–3.8× for good schedules (SMT
  helps a latency-bound FP loop). False sharing: adjacent vs padded counters 42× slower at 2 threads, 121× at 4
  (predicted "several times": far worse). Sum of 2·10^7: reduction 0.18 ns/add, atomic 33 (185×), critical 85 (474×)
  (predicted 10–50× / ~100×: worse). Tasks fib(32): no cutoff 325× slower than serial, cutoff 20 1.8× faster.
  Reduction results differ at ~1e-13 across 1–4 threads (FP addition not associative) ✓.
- **M9 measured:** saxpy in L1 8.1 → 33.5 GFLOP/s at -O3 AVX2 (4.1×, predicted 4–8 ✓), from DRAM 4.0 → 4.6 (1.17×,
  predicted ~1.2 ✓). Aliasing: GCC "versioned the loop for vectorization because of possible aliasing", so `restrict`
  changed nothing (0.09 ns/elem both) ✓. AoS vs SoA 6–8× (predicted 2–3: AoS moves 32 B per particle for 8 useful).
  GEMM n = 1,024: ijk 0.58, ikj 29.4 (51×), tiled 25.0 / 47.6 / 67.7 (1/2/4 threads), MKL 88 / 167 / 239 GFLOP/s.
  Tiling did not pay at 1,024 (working set fits) but did at 2,048: ikj 13.1 vs tiled 24.5 (1.9×). Cachegrind (n = 256):
  D1 miss rate ijk 49.7% vs ikj 4.9% vs tiled 5.1% (16× fewer misses); LL misses identical (14.6 k compulsory). gprof:
  saxpy 54% of samples over 488,481 calls, AoS 13% vs SoA 2.6%: calls by instrumentation, time by 100 Hz sampling.

## 2026-11-24: M11a and M10 expectations (written before measurement)
- **M11a (critical batch size, W12 §6.6; 6ND / MFU, W12 Topic 1):** character-level GPT (4 layers, d = 256, 4 heads,
  context 128, ~3.2M parameters) trained on the course notes themselves (525 KB, 143 characters; 90/10 split) with
  AdamW until validation loss ≤ 2.0 nats/char (uniform would be 4.96). Batch sizes 4–256 sequences, three learning
  rates each, keeping the fastest. Expected: below the critical batch size, doubling B halves the steps (examples
  constant); above it, steps barely fall. McCandlish's (S/Smin − 1)(E/Emin − 1) = 1 fits the points, with
  B_crit = Emin/Smin between 16 and 128 sequences (2k–16k tokens). Hardware efficiency moves the other way: MFU
  (6N × tokens/s over the measured 17.7 TFLOP/s) rises with B from ~1–2% to 20–30%. The best batch is where both meet.
- **M10 (MPI collectives and overlap, W9–11):** 4 ranks on the laptop's shared memory, MPI_Allreduce forced to each Open
  MPI algorithm for 8 B–64 MB: recursive doubling fastest for small messages (log p steps, latency-bound), ring and
  Rabenseifner fastest for large (bandwidth-optimal, 2(p−1)/p · n), basic linear worst for large (the root reduces all
  p−1 messages). Non-blocking MPI_Iallreduce of 64 MB overlapped with ~50 ms of numpy compute: with no MPI calls during
  the compute, little overlap (< 20%: the library only progresses inside MPI calls); polling MPI_Test every ~1 ms
  during the compute: > 70% of the communication hidden.

## 2026-11-24: session 5 predictions (M4, M5, M11b, M12), written before any T4 run
- **E15 / M4, speculative decoding** (1.5B target, 0.5B draft; no inherited penalty in all three configs): draft token
  cost c ≈ 0.32 of a target step (weight bytes 0.99 / 3.09 GB); verifying k + 1 tokens ≈ 1.1 memory-bound target steps.
  Expected tokens per round (1 − α^(k+1)) / (1 − α). α = 0.7: k = 2 → 1.26×, k = 4 → 1.16×; α = 0.8: k = 2 → 1.40×,
  k = 4 → 1.41×. **Prediction:** single-user TPOT improves 1.15–1.4×, k = 2 ≥ k = 4 unless α ≥ 0.8; at 64 users,
  throughput falls 20–40% (verification turns spare bandwidth into compute the batch no longer has).
- **E16 / M5, stragglers** (replica on GPU 1 time-shared 50% with a matmul loop): at 128 users JSQ throughput ≥ 1.3×
  round-robin and p95 ≥ 30% lower (E11 without a straggler: within 3%).
- **X_ddp / M11b, data-parallel training** (GPT d = 512 × 8 layers ≈ 25.6M parameters, 102 MB fp32 gradients; 16 × 256
  tokens per GPU; ring all-reduce over the measured link, 102 MB / 3.9 GB/s ≈ 26 ms + ~95 µs per bucket):
  1-GPU step ≈ 65–80 ms (6N·T = 0.63 TFLOP at ~8–10 TFLOP/s). Weak-scaling efficiency: buckets of 25 MB (default,
  overlapped with backward; the last bucket is exposed) 0.85–0.92; 1 MB buckets (~100 all-reduces, latency) 0.80–0.88;
  200 MB (one all-reduce after backward, no overlap) 0.72–0.76; accumulation of 4 micro-batches without no_sync
  0.85–0.92, with no_sync 0.95–0.98.
- **X_ddp / M12, FSDP FULL_SHARD** (whole model as one unit, no auto-wrap): peak memory per GPU ~150 MB below DDP
  (gradients + Adam state halved; the full parameters are still gathered for compute because nothing is wrapped
  finer), step 10–20 ms slower than DDP (all-gather + reduce-scatter = 1.5× DDP's traffic).
- **E15 addition, n-gram speculation** (`spec-ngram4`: proposals copied from earlier text, no draft model): our chat
  prompts are short and salted, so answers rarely repeat their prompt; acceptance < 0.2 and single-user TPOT
  0.9–1.05× of baseline (no gain, little cost). It is also the fallback if vLLM 0.33 rejects the draft-model method.
- **M11a measured** (`learning/gpt/critical_batch.py`, `critical_batch_fit.py`; t24, f18; 33 runs): fastest run per batch
  B = 4..256 sequences: steps 2,560 / 1,280 / 768 / 384 / 256 / 192 / 160; examples 10.2k / 10.2k / 12.3k / 12.3k / 16.4k /
  24.6k / 41.0k: perfect data parallelism up to B = 32, then examples are wasted. McCandlish fit: Smin 117 steps, Emin
  9,516 sequences, **B_crit = 81 sequences (10.4k tokens)**, inside the predicted 16–128 ✓. MFU rises 4.7 → 34.7% with B
  (predicted 1–2 → 20–30%: higher at small B than expected): the statistically efficient batch (≤ B_crit) and the
  hardware-efficient batch (large) meet around 64–128. The first sweep's fastest learning rate sat at the top of its
  grid for every B ≤ 128; a second sweep at 4× and 8× was never faster (ties or slower), so all optima are interior and
  the fit stands. Eval every 2,048 sequences: examples-to-target resolved to ±10–20%.
- **M10 measured** (`scripts/mpi_collectives.py`, Open MPI 5.0.11, 4 ranks on shared memory): recursive doubling fastest
  for 512 B–128 KB (3.6–59 µs), Rabenseifner fastest at 32 MB (41.2 ms; ring 46.3), recursive doubling slowest at 32 MB
  (78.3 ms: whole vector every step), basic linear second slowest (70.6) ✓; crossover ~512 KB. **Surprise:** Open MPI's
  default choice is 3–5× slower than the best at small sizes (11–18 vs 2.6–3.6 µs): its decision rules are tuned for
  clusters. Overlap (64 MiB Iallreduce vs ~100 ms of compute): a first run let each rank's numpy start 4 BLAS threads
  (16 threads on 4 vCPUs) and measured oversubscription; with one BLAS thread per rank: p = 2: 31% hidden with no MPI
  calls, 57% polling MPI_Test (predicted < 20% / > 70%); p = 4: 0% / 9%. **Lesson:** on shared memory the "network" is
  the CPUs copying, so a transfer only overlaps with compute when a core is free to do it: overlap needs an idle resource.
- **Also checked:** vLLM 0.19 runs draft-model speculative decoding (0.5B drafting 0.5B: 42/42 accepted) but disables async
  scheduling for it, a confound for E15 (the baseline keeps async scheduling). E15 gains `spec-ngram4` as a contrast.

## 2026-11-24: N-series plan; N1 and N5 expectations (written before measurement)
- Approved: N1 pipeline parallelism, N5 MFU playbook, N2 mixed precision, N6 HPL vs HPCG, N9 SJF vs FCFS, N4 ZeRO stages.
- **N1a, GPipe by hand** (GPT d = 512 × 8 layers, 25.6M parameters, split 4 + 4 layers over the two T4s, fp32, batch 16 ×
  256 tokens split into m micro-batches; all forwards, then all backwards; activations and their gradients sent with
  NCCL send/recv). Pipeline efficiency E(m) = T_1GPU / (2 · T_pipe). The bubble model gives E = m / (m + p − 1) with
  p = 2: 0.50, 0.67, 0.80, 0.89, 0.94 for m = 1, 2, 4, 8, 16. Two corrections pull it down at large m: small micro-batches
  run less efficiently (measured separately as one GPU with m-way gradient accumulation), and each micro-batch sends
  (16/m) × 256 × 512 × 4 B forward and back over the 3.9 GB/s link (~4 ms per step in total). Predicted: E rises from
  ~0.5 to a peak of ~0.75–0.85 at m = 4–8 and falls slightly at m = 16.
- **N1b, vLLM pipeline parallelism** (`--pipeline-parallel-size 2`, same loads as E11): single-request TPOT 5–15% worse
  than one GPU (two half-model stages in sequence plus a hop per token), saturated chat throughput 1.5–1.9× one GPU:
  between tensor parallelism (1.3×) and two replicas (2.0×).
- **N5, the MFU playbook** (W12 case study; the same GPT, one change at a time, MFU = 6N · tokens/s over the measured
  FP16 ceiling): (0) fp32, batch 8, data made on the CPU and copied from pageable memory every step: ~2–4% (T4), the
  data-starved pattern visible as GPU idle between steps; (1) data prefetched on the GPU: small gain at this size;
  (2) AMP fp16: 2.5–3× (tensor cores); (3) fused AdamW: +5–10%; (4) batch 8 → 32: +20–40%; (5) torch.compile: +10–25%.
  End: ~30–40% of the measured ceiling on the T4.
- **N1a built** (`learning/gpt/pipeline_train.py`): GPipe over two stages with NCCL send/recv (gloo through host memory
  for one-GPU smoke tests). Correctness: after 3 training steps the sum of all parameters matches the single-GPU run to
  1.6e-9 relative (same init, same data; only summation order differs). Timing waits for the T4s (`X_pipe`, m = 1..16).
- **N5 laptop** (`learning/gpt/mfu_playbook.py`, MFU over the measured 17.7 TFLOP/s): naive 16.4% (higher than the 2–4%
  predicted for the T4 because the laptop's FP32/FP16 gap is 4×, not 6×); data on GPU 0.98× (batch too small to
  matter); AMP fp16 1.94× (predicted 2.5–3×); **fused AdamW 1.25× (predicted +5–10%: ~100 parameter tensors × per-tensor
  kernels = launch-bound optimiser)**; batch 32 1.24× ✓; torch.compile 1.10× ✓; final 53.7%. The T4 run (`X_mfu`,
  peak 23.2 TFLOP/s) is the test of the 30–40% prediction.
- **Session 5 launch list** (after the 28 Nov quota reset): E15_spec_decode E16_stragglers E17_pipeline E12_profile
  X_ddp X_pipe X_mfu. Estimated ~3 GPU-hours.

## 2026-11-24: N2 and N6 expectations (written before measurement)
- **N2 (mixed precision, DRAM/FP/BF notes):** the 3.2M-parameter char GPT on the course notes, same seed and data, 800
  steps, five ways: fp32; autocast fp16 without loss scaling; autocast fp16 with GradScaler; autocast bf16; and pure fp16
  (weights and optimiser in fp16, no fp32 master copy). Expected: fp32, bf16 and fp16 + scaler end within ~2% of each
  other in loss; fp16 without scaling close too at this scale (losses ~1–4, gradients rarely below fp16's 6e-8), with a
  measurable fraction of gradient values that would underflow; **pure fp16 stalls**: Adam updates of ~lr = 2e-3 × O(1)
  relative are fine, but weight increments below half an fp16 ulp of the weight (ulp at 0.05 ≈ 3e-5) round away, so
  loss plateaus well above the others. Speed: fp16/bf16 ~1.5–2× fp32 on tensor cores.
- **N6 (HPL vs HPCG, W1–2 benchmarks; W3–4 sparse formats):** HPL-like dense LU solve (2/3 n³ FLOPs) vs HPCG-like conjugate
  gradient on a 27-point 3D stencil in CSR (each SpMV 2 FLOPs per nonzero, ~12 bytes moved per nonzero: AI ≈ 0.17 FLOP/B).
  Expected: dense LU at 60–90% of the processor's measured GEMM ceiling (CPU fp64; laptop GPU fp32, since GeForce fp64 runs at
  1/64 rate); sparse CG at 1–5% of peak, within 2× of bandwidth × 0.17 (CPU ~25 GB/s → ~4 GFLOP/s; GPU ~180 GB/s → ~25–30).
  The same hardware ranks ~20–100× apart depending on which benchmark is asked: why Top500 (HPL) and HPCG lists differ.
- **N2 measured** (`learning/gpt/mixed_precision.py`; laptop, 800 steps, lr 2e-3): val loss fp32 1.717, fp16 + scaler 1.718,
  bf16 1.723, fp16 no scaler 1.729 (all within 1% ✓), pure fp16 (eps 1e-4) 1.758 (+2.4%); pure fp16 with eps 1e-8: NaN from
  the first evaluation (eps rounds to 0 in fp16). Speed: fp16/bf16 1.8–1.9× fp32, pure fp16 2.45×. Of fp32 gradient values,
  0.5% are below fp16's smallest subnormal and **45% below its smallest normal** (lost precision without scaling).
  **Prediction wrong:** pure fp16 did not stall at lr 2e-3: Adam's normalised updates (~2e-3) dwarf the fp16 ulp near the
  weights (~3e-5). At lr 3e-5 it falls progressively behind (3.043 vs 2.979 at step 800), and a direct count shows why:
  per step, **3.2% (lr 2e-3) vs 21.5% (lr 3e-5)** of weights with a nonzero gradient are left unchanged because the
  increment rounds away. fp32 master weights exist for small-learning-rate training such as fine-tuning.
- **N6 measured** (`learning/hpc/hpl_hpcg.py`; 27-point stencil 64³, 6.86M nonzeros): CPU fp64 GEMM 149, LU 91 (61% ✓),
  SpMV 3.3 (2.2%, 21 GB/s effective ✓), CG 3.0 GFLOP/s (2.0%). GPU fp32 GEMM 4,499, LU 1,378 (31%: below the predicted
  50–80%, panel factorisation is latency-bound at n = 4,096), SpMV 19.9 (0.44%, 124 GB/s), CG 20.5. GPU fp64 GEMM only
  128 GFLOP/s (GeForce fp64 cut, below the CPU), LU 115, SpMV 18.2 (154 GB/s: bandwidth-bound work barely notices fp64),
  CG 17.0. HPL/HPCG ratio: CPU 30×, GPU fp32 67×, GPU fp64 7×. The laptop GPU is no better than the CPU on fp64 HPL yet
  5–6× better on HPCG: the two benchmarks rank the same machines in different orders.

## 2026-11-25: N4 expectations (ZeRO stages on 2 × T4; written before any T4 run)
Model state per GPU for the 25.6M-parameter GPT (fp32: parameters 102 MB, gradients 102 MB, Adam moments 205 MB; activations
A are the same in every variant, so differences in peak memory are differences in model state):
- DDP: 410 MB + gradient buckets (a separate 102 MB copy unless gradient_as_bucket_view) ≈ 512 MB + A.
- ZeRO-1 (DDP + ZeroRedundancyOptimizer: optimiser state sharded): ≈ 410 MB + A (−102).
- ZeRO-2 (FSDP SHARD_GRAD_OP: gradients and optimiser sharded, parameters kept gathered between forward and backward):
  ≈ 102 + 51 + 102 = 255 MB + A.
- ZeRO-3 (FSDP FULL_SHARD), whole model as one unit: the full parameters are gathered for compute: ≈ 306 MB + A;
  wrapped per transformer block: one block (≈ 12.6 MB) gathered at a time: ≈ 217 MB + A, the smallest.
Step time: ZeRO-1 ≈ DDP (+ a parameter broadcast after the step); ZeRO-2/3 add an all-gather per pass (1.5× DDP's
traffic); per-block wrapping adds per-layer collective latency (16 more all-gathers per step at ~95 µs each ≈ +1.5 ms)
but lets them overlap with compute.
- **N4 built:** `ddp_train.py` gains `--mode zero1` (DDP + ZeroRedundancyOptimizer), `--sharding grad_op` (ZeRO-2) and
  `--wrap block` (per-block FSDP units); X_ddp runs all of them on the T4s. One-process smoke test (nothing is sharded with
  one rank): peak 1,089 MiB DDP vs 993 MiB FSDP: the 96 MiB difference is DDP's separate gradient buckets, as predicted
  (102 MB). The sharding savings need the two T4s.

## 2026-11-25: N9 expectation (SJF vs FCFS), frozen before the run
- `learning/queueing/sjf.py predict` (simulator gains `policy="sjf"`, non-preemptive by known answer length; laptop
  calibration; vLLM capped at 8 running; chat answers uniform 16–256 tokens): FCFS → SJF mean latency 2.7 → 2.2 s (16 users),
  5.4 → 3.6 (32), 10.8 → 6.0 (64); short answers (≤ 64 tokens) 1.7/4.4/9.8 → ~0.5 s; long answers (≥ 192) p95 4.3/7.3/12.8 →
  19/72/98 s (starvation); throughput unchanged (~5.9 req/s). Caveat written now: a 60 s window truncates the longest waits.
- **N9 measured** (L16_sjf, laptop, t25): FCFS → SJF mean latency 1.94 → 1.51 s (−22%; predicted −18%), 3.96 → 2.84 (−28%;
  −34%), 8.38 → 4.44 (−47%; −45%) ✓; short answers 0.45 s (predicted 0.50) ✓; long-answer p95 3.0 → 11.3, 5.2 → 44.2,
  9.6 → 52.1 s (predicted 19 / 72 / 98: same shape, smaller, as the 60 s window truncates the longest waits);
  throughput unchanged (7.6–8.3 req/s) ✓. The simulator's absolute FCFS latencies were 30–40% high: the uncapped,
  penalty-free laptop engine served 8.0 req/s against the model's 5.9. **Lesson:** SJF is a mean-vs-tail trade: it
  minimises mean waiting (Kleinrock) by charging the long requests, so a serving SLO on p95 must cap starvation
  (e.g. ageing the priority), not just sort by length.

## 2026-11-25: N10, batch buckets for our continuous batcher (expectation written before the timing runs)
- Built: one CUDA graph per batch bucket (1, 2, 4, 8, 16) over cache views that alias one static cache; active sequences
  kept packed at the front (a retiring sequence's slot is refilled by moving the highest active one: one KV-window copy);
  each step replays the smallest bucket covering the active slots. `scripts/continuous_batching_check.py` now also runs
  with buckets: 7 slot moves + 1 compaction, every request's 12–100 tokens identical to decoding it alone, eager and graphs.
- **Expectation:** per-step cost follows the bucket (T4 graph check, 0.5B: B = 1 9.4 ms vs B = 16 17.8 ms). Single-user TPOT
  falls 40–50% (T4, 1.5B, 512-column cache: 40.8 → 22–26 ms, near the static graph decoder's 20.8); at 4 users ~30%;
  at ≥ 16 users unchanged within 5% (the 16 bucket runs anyway). Slot moves cost < 0.1 ms each (≤ 6 MB per move).
- **N10 laptop measured (L17):** TPOT without → with buckets 12.9 → 11.8 ms at 1 user (−8%), 14.1 → 13.5 at 4 (−4%),
  17.8 → 18.1 at 16 (+2%). **Prediction (−40–50%) falsified on the laptop**, and the reason was already in our data: the
  laptop graph check (512-column cache) costs 13.8 ms at batch 1 and 13.9 ms at batch 16. Extra rows are free when the
  step is weight-streaming-bound, so there is nothing for buckets to remove except bookkeeping. On the T4 the same check
  costs 9.4 → 12.9 ms from batch 1 to 8 (+37%) and ~17.8 ms at 16 (+90%): its per-row attention is expensive, which is
  where the 89 → 41 ms batcher numbers came from. **Lesson:** I took the reference ratio from the T4 and applied it to the
  laptop; the gain of an optimisation is a property of (workload, hardware), not of the optimisation. The T4 prediction
  (40.8 → 22–26 ms at 1 user) stands for session 5 (`hf-cb16-graphs-chat-L512-buckets`).

## 2026-11-25: N10b and N7 plans and expectations (written before measurement)
- **N10b, when do batch buckets pay?** Model the decode step as t(b, L) = t0 + b · (c0 + c1 · L): weight streaming and
  fixed costs t0, plus a per-row cost that grows with the cache columns L every row attends over. The laptop has
  c(512) ≈ 0 (13.8 ms at b = 1 and 16). Plan: measure t(b, L) for b = 1..16, L = 512 / 1,024 / 2,048 with the graph decoder,
  fit, and freeze the model's prediction of the served gain at L = 2,048 (L17b) before running it. Expected qualitatively:
  per-row cost grows with L (each row reads L × 12 KB of KV: 2,048 columns × 16 rows ≈ 400 MB against ~1 GB of weights),
  so at L = 2,048 buckets save tens of percent at 1 user even on the laptop.
- **N7, energy of compute vs data movement** (NVML cumulative energy counter, laptop RTX 3050 Ti, 8 nm, GDDR6): long runs of
  (a) FP16 tensor-core GEMM, (b) a DRAM-sized copy, (c) an L2-resident copy, plus idle; energy per FLOP and per byte, both
  total and above idle. Expected (board level): FP16 GEMM 2–5 pJ/FLOP; DRAM 80–250 pJ/byte; L2 20–80 pJ/byte; per 2-byte fp16
  operand fetched from DRAM ≈ 50–200× a FLOP (the lecture's ~100×). Applied to decode of the 0.5B (≈ 0.99 GB of weights
  streamed per step): batch 1 ≈ 0.1–0.25 J/token of dynamic energy plus idle power × step time; batch 16 roughly 10×
  less per token. Compared afterwards with the energy measured in the laptop's served runs.
- **N10b microbenchmark** (`scripts/bucket_model.py`, laptop, graph decoder): step ms at b = 1/2/4/8/16: L = 512: 9.06 / 9.41 /
  9.35 / 9.71 / 9.66; L = 1,024: 10.36 … 10.62; L = 2,048: 11.14 / 11.80 / 11.91 / 11.96 / 12.53. The two-term model
  misfit (negative per-row cost: one row also slows with L); with a per-step cache-length term,
  t = 8.58 ms + 1.41 µs·L + b·(12.6 µs + 26.9 ns·L), max error 0.39 ms. **My qualitative expectation ("tens of percent at
  L = 2,048") is falsified by the microbenchmark itself:** buckets can save at most 11% at 1 active row and 5% at 4.
  Open point: 26.9 ns per row-column is ~465 GB/s of K/V bytes (512 B per row-column across 24 layers), above the DRAM
  bandwidth, so the attention kernel is not reading every masked column from DRAM; not verified why.
- **Frozen for L17b (served, L = 2,048):** TPOT with buckets −5 to −11% at 1 user, −2 to −5% at 4, unchanged (±3%) at 16.
- **N10b served (L17b, L = 2,048):** TPOT 15.72 → 14.14 ms at 1 user (−10.1%; frozen −5 to −11% ✓), 16.90 → 15.99 at 4 (−5.4%;
  frozen −2 to −5%, just outside), 20.55 → 20.51 at 16 (✓). Throughput at 16 users 5.91 vs 5.36 req/s with equal TPOT (1 rep,
  variable answer lengths: noise or slot-move overhead; not resolved). **Lesson from N10 as a whole:** the first prediction
  failed by borrowing the T4's per-row cost; measuring t(b, L) on the target machine and fitting a three-term model then
  predicted the served gain within a point or two.
- **N7 measured** (`learning/energy/energy_per_op.py`, laptop, NVML energy counter): idle 13.5 W (P8, 210 MHz); FP16 GEMM
  17.5 TFLOP/s at 86 W = **4.2 pJ/FLOP** dynamic (predicted 2–5 ✓); DRAM read 179 GB/s at 56 W = **239 pJ/byte** (80–250 ✓);
  the same Triton kernel re-reading 512 MiB from DRAM: 178 GB/s, **274 pJ/byte**, vs a 512 KiB L2-resident footprint:
  **1.06 TB/s, 66 pJ/byte** (20–80 ✓): DRAM costs 4.1× L2 per byte. **Per fp16 operand from DRAM ≈ 115–130× a FLOP**
  (the lecture's ~100× ✓). Two first attempts measured the instrument: NVML polling inside the loop idled the GPU under
  WSL (rates halved), and an "L2 copy" with one launch per 512 KiB measured launch overhead.
- **N7 applied to serving:** vLLM on the laptop measured 0.55 J/token at 1 user and 0.048 J/token at 16 (1.83 / 21.0
  tokens/J). Model: weight streaming 0.99 GB × 274 pJ = 0.27 J per step (half of the 1-user token), FLOPs 1 GFLOP × 4.2 pJ =
  0.004 J (< 1%); the rest is the GPU's static power at full clocks (~65 W active vs 13.5 W idle at P8). Batch 16 amortises
  both: 11.5× fewer joules per token (predicted ~10× ✓). Decode energy is data movement plus keeping the GPU awake;
  arithmetic is negligible. T4 version added to session 5 (`X_energy`).
