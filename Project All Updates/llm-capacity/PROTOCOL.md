# Experiment protocol

Written on 22 Nov 2026, **before** the second measurement campaign. Hypotheses and pass/fail criteria
are fixed here so results cannot quietly reshape the questions. Changes after this date are logged
at the bottom with a reason.

## 1. Objective

> Maximise the number of concurrent chat users one GPU can serve while every request meets a stated
> latency SLO, explain what limits it with measurements and first-principles models, and predict it
> for unseen workloads.

System under test: vLLM 0.33 serving Qwen2.5-1.5B-Instruct (FP16) on one NVIDIA T4 (Kaggle).
Baselines: a hand-written Hugging Face server with no batching, then static batching
(`servers/hf_baseline_server.py`).

## 2. Definitions

| Term | Definition |
|---|---|
| Closed-loop level *N* | *N* users; each sends, waits for the whole answer, thinks *Z* s (default 0), repeats |
| Open-loop level λ | Arrivals at λ req/s (Poisson, or gamma with CV 3 for bursts), independent of completions |
| Window | Per level: 10–15 s warm-up (discarded), 45–60 s measured, then drain (logged, flagged) |
| Throughput *X* | Completions inside the window ÷ window length |
| TTFT, TPOT, ITL | First-token time; (latency − TTFT)/(tokens − 1) per request; gaps between streamed chunks |
| Latency percentiles | Over requests *sent* in the window, so slow requests are never dropped |
| Goodput | Completions in the window that met every SLO clause, per second |
| Capacity | Largest *N* (or λ) at which the SLO holds, interpolated linearly between levels |
| Repeat | Fresh server process, fresh prompts (salted by run id), same config; ≥ 3 for headline results |

### SLOs
| Name | Clauses | Rationale |
|---|---|---|
| strict | TTFT p95 ≤ 1 s, TPOT ≤ 50 ms | Interactive chat: answer starts within a second, streams well above reading speed |
| relaxed | TTFT p95 ≤ 2 s, TPOT ≤ 100 ms | Internal tools: still faster than reading speed (~150–200 ms/token) |
| p95 ≤ 5 s / ≤ 10 s | End-to-end p95 | Batch-style document summarisation |

The initial plan proposed ITL ≤ 20 ms as strict. A single user on a T4 already sees ~20 ms per
token, the memory-bandwidth floor plus overhead (see `results/tables/t2_first_principles.md`), so
that target would make capacity zero by construction. It was raised to 50 ms.

### Workloads (`capbench/workloads.py`)
- **chat**: one short question (~40 prompt tokens with the chat template), 128 output tokens.
- **doc1500-unique**: a 1,500-token synthetic document, unique per request, plus a question; 128 out.
- **doc1500-reuseH**: a fraction H of requests carry the run's shared document (cacheable prefix).
- Output length is **fixed** (`ignore_eos`, `min_tokens` = `max_tokens`), so tokens/s and requests/s compare
  across configs. The smoke test let EOS decide (60–104 tokens), which mixed answer length into throughput.

## 3. What the smoke test (15 Nov) already established

| Finding | Evidence |
|---|---|
| KV-cache sizing formula is exact | 320,564 predicted vs 320,736 tokens reported (0.05%) |
| Long unique prompts saturate at ~1.4–1.5 req/s | Plateau in `ablation_long_prefix_OFF` and `kaggle_t4_longunique2` |
| The plateau is prefill-bound | Engine log: 2.0–2.6k prompt tok/s vs < 150 generated tok/s at saturation; queue builds |
| Past the knee, latency ≈ N / X_max | 11.4 s and 22.9 s predicted vs 11.5 s and 22.8 s measured at 16 and 32 users |
| Prefix caching gives 1.9–5.7× throughput on a repeated document | `ablation_long_prefix_ON/OFF` |
| Memory is not the binding constraint | KV fits ~200 sequences of 1,500 tokens; SLOs allow 3–10 |
| One run was contaminated | `kaggle_t4_longunique.csv`: prompts reused across levels, TTFT 0.1 s at ≥ 10 users |
| The old harness under-reports capacity at high N | Throughput over total wall time includes ramp-up and drain (2 requests per user at N = 80) |

A calibrated iteration-level simulator (`capbench/simulator.py`) reproduces the five held-out runs
with a 4–15% median throughput error and 4–12% median p50-latency error (`results/tables/t5_validation_error.md`).

## 4. Hypotheses

Each hypothesis states what would **refute** it. An experiment that refutes its hypothesis is still a
result and still goes in the report.

| ID | Hypothesis | Test | Refuted if |
|---|---|---|---|
| H1 | Long unique prompts are **prefill-bound**: saturated X ≈ 1 / D_prefill | E1_calib_prefill gives D(L); E2/E3 give X_max | X_max deviates > 15% from 1/D_prefill(1,500) |
| H2 | On the T4, **attention, not GEMM**, dominates long prefill (Triton backend, no FlashAttention-2 on sm_75) | E1 TTFT(L) curvature; kernel profile (`profile_kernels.py`); laptop sm_86 with FA2 | Attention < 40% of kernel time at L = 1,500 |
| H3 | Decode is **memory-bound**: step ≈ t_w + b1·B·ctx, t_w ≥ 9.6 ms (weights / 320 GB/s) | E1_calib_decode | Step time falls below the weight-streaming floor, or grows sub-linearly in B·ctx |
| H4 | Prefix-cache gain is **nonlinear in reuse h**: X(h) ≈ 1 / ((1−h)·D_pf + D_rest) | E3_prefix_reuse | X(0.5) is closer to X(1.0) than to X(0) |
| H5 | **Continuous batching** dominates: vLLM > static > serial capacity under every SLO | E2_baseline_ladder | Static batching matches vLLM on chat within CI |
| H6 | The chunked-prefill token budget **trades TTFT for ITL tail** at equal throughput | E4_chunked_prefill | Throughput changes > 10% across budgets, or ITL p99 does not fall with smaller budgets |
| H7 | **INT4 AWQ** helps decode-bound chat but not prefill-bound documents on a T4 | E6_quantisation + quality check | Document capacity rises > 15%, or chat capacity does not rise |
| H8 | **CUDA graphs** remove a CPU launch floor of several ms per step at small batch | E7_cuda_graphs | Eager TPOT at B = 1 is within 2 ms of graphs |
| H9 | **Open-loop** latency has an M/G/1-like knee; bursty (CV 3) arrivals reach the SLO limit at a lower rate | E8_open_loop | Knee location identical for Poisson and gamma within CI |
| H10 | The calibrated simulator **transfers across model sizes** using only architecture constants (scaled by parameter and KV bytes) | E9_model_size, predictions frozen before running | Held-out capacity error > 25% |
| H12 | **Our CUDA-graph decoder** removes most of eager HF's per-step CPU overhead: single-user TPOT falls ≥ 2× on the T4 VM (4 vCPUs), less at large batch | E2 `hf-static16-graphs-*` vs `hf-static16-*`; `scripts/graph_decode_check.py` | Single-user TPOT falls < 1.3× |
| H11 | **Scale-up vs scale-out on 2×T4 (PCIe):** TP = 2 speeds long-prompt prefill < 1.6× (per-layer all-reduce over PCIe, no NVLink); two replicas behind our router give ≥ 1.8× saturated throughput but no single-request speed-up | E11_two_gpus (single, tp2, dp2-rr, dp2-jsq) | TP prefill speed-up ≥ 1.8×, or DP throughput < 1.6× |
| H13 | **Attention kernel choice moves the T4 prefill bottleneck** (follows from H2): FlexAttention changes the quadratic prefill term and long-document capacity, not short prompts | E13_attention_backend | Neither TTFT(1,900) nor saturated req/s changes beyond the repeat CI |
| H14 | **Join-shortest-queue beats round-robin** on p95 latency at equal throughput when answer lengths vary (N = 2, so power-of-two-choices = JSQ) | E11 dp2-jsq-chat vs dp2-rr-chat | p95 difference within CI at every level |

## 5. Procedure (applies to every run)
1. Change one variable per comparison; everything else comes from `configs/experiments.json` defaults.
2. Fresh server per (config, repeat); three warm-up requests before the first level.
3. Prompts are salted with (run id, level, index): no accidental cache hits across levels or repeats.
4. Run order shuffled with a fixed seed; the runner logs every run to `results/RUNLOG.csv`.
5. Record the environment (`manifest.json`: GPU, driver, power limit, clocks, package versions, exact server command).
6. GPU telemetry every 0.5 s (utilisation, memory, power, SM/memory clock, throttle reasons) and vLLM
   `/metrics` every 1 s (running, waiting, KV usage, preemptions, prefix-cache hits).
7. Report means over repeats with Student-t 95% CIs; flag any config-level with throughput CV > 5%.
   Compare configs with ratio + bootstrap CI, Hedges' g and Welch's t-test together; a difference without p < 0.05 is
   reported as "not significant". Capacity-under-SLO gets a hierarchical-bootstrap CI (repeats, then requests).
   Headline claims need ≥ 3 repeats (with 2, a bootstrap over repeats is too narrow); `repeats_needed()` sizes
   further repeats from the measured CV.
8. Sanity check per level: Little's law, mean in-flight ≈ X · mean latency (closed loop).

## 6. Model validation protocol
- **Calibrate** only on: E1_calib_prefill (single-user TTFT vs L) and E1_calib_decode (batch sweep).
- **Freeze** the calibration (`results/calibration_*.json`, committed with a date) before looking at E2–E9.
- **Predict** capacity for every held-out config and write the predictions down first.
- **Report** predicted vs measured with absolute and % error; explain the three largest misses.

## 7. Threats to validity
| Threat | Mitigation |
|---|---|
| Shared cloud GPU (noisy neighbours, thermal and power throttling at 70 W) | 3 repeats in shuffled order; clocks/power/throttle reasons logged; CV reported |
| Load generator on the same 4-vCPU VM as the server | Async client (one process); check client CPU in manifest; Little's-law check catches client stalls |
| Synthetic text ≠ real traffic | Token-controlled synthetic docs for causality; ShareGPT-style dataset mode for realism (`--workload` JSON kind=dataset) |
| Closed loop hides queue explosions | E8 open-loop arrivals |
| One model family, one GPU | E9 sizes 0.5B–3B; laptop Ampere check for H2; T4 limitations stated, not generalised |
| Greedy decoding only | Stated; sampling does not change FLOPs or bytes per token |
| vLLM version drift | Version pinned (0.33.0) and recorded; flags that changed are logged in the journal |

## 8. Change log
- 22 Nov 2026: protocol written. Strict SLO ITL raised from 20 ms to 50 ms (see §2).
- 22 Nov 2026 (later): E2 chat switched to variable answer lengths (16–256), because fixed lengths hide static
  batching's head-of-line blocking (found on the laptop). H12 added after laptop microbenchmarks showed that
  ~75% of an eager HF decode step is CPU launch overhead; E2 gains two `--cuda-graphs` configurations.
- 22 Nov 2026 (evening): harness cross-check. E0 gains native vs NVIDIA AIPerf configs (same server, same workloads,
  AIPerf with temperature 0 to match). Pass criterion: TTFT p50 and TPOT within 10%; throughput compared through
  Little's law, because AIPerf drove only 7.3 of 8 requested concurrent requests on the laptop.
- 22 Nov 2026 (evening): deeper work D1/D2. E11 gains level 1 (single-request TP speed-up) and doubled-load levels for weak
  scaling; `capbench/scaling.py` and `scripts/scaling_analysis.py` compute strong/weak efficiency and the Amdahl serial fraction.
  **First-principles TP prediction, frozen before any E11 data** (`capbench/specs.py`, Megatron split, two all-reduces of
  the hidden state per layer, ring all-reduce over PCIe 3.0 x16 at 12 GB/s peer-to-peer or 6 GB/s via host):
  prefill of a 1,408-token prompt 1.74–1.86× (all-reduce 22–43 ms of 560 ms); decode step at B = 1 1.54–1.68×
  (56 all-reduces × 25–40 µs latency against a 15 ms step); at B = 32 1.73–1.83×. Communication intensity 7,616 FLOP/B
  exceeds the PCIe ridge (5,417 FLOP/B at 12 GB/s), so TP prefill should be compute-bound, not link-bound. This **contradicts
  H11's registered "< 1.6×" for prefill**. H11 stays as registered and E11 tests both; a measured speed-up well below 1.74×
  means overheads outside the model (scheduling, sampling, the parallel fraction < 1), which the Amdahl fit quantifies.
  D2: every run's 0.5 s GPU log now yields power, energy per request and per output token, tokens per joule, mean SM clock
  and the power-capped share of samples (`capbench/energy.py`).
- 22 Nov 2026 (later): enhancement plan Tier A. E13 (attention backend, H13) added; E11 expanded with our data-parallel
  router (`servers/router.py`, `servers/launch_dp.sh`) to compare scale-up vs scale-out (H11 sharpened, H14 added).
- 22 Nov 2026 (night): F1 / L14 scored against its frozen prediction: the ordering by document share held, the magnitude did
  not (strict capacity 96 / 80 / 65 measured vs ≥ 256 / 200 / 112 predicted). Diagnosed as frontend CPU saturation
  (bare engine 15× faster than the served run at equal batch). Recorded as a falsified prediction; the model is not
  refitted to it. Any E14 run on the T4 must log client and server CPU.
- 23 Nov 2026: session 2 scored. H4 holds; H6 falsified as registered (throughput spread across budgets > 10%); H12 partly
  falsified (chat 1.37×, docs 1.10× vs registered ≥ 2×; the weight-stream bound 1.64× explains it); H13 holds for prefill
  (−11% TTFT) while decode is 1.7–3× slower. Added E2 `hf-cb16-graphs-chat-L512` with a frozen expectation: single-user
  TPOT < 35 ms if full-width attention explains the batcher's 89 ms (> 60 ms falsifies). AIPerf install fixed for session 3.
- 23 Nov 2026 (night): front-end planner term added and tested blind (L15: one of two mixes within 1%, the other −43%).
  Diagnosis chain L14b/L14c/L14d registered one at a time before each run. Main cause found: the repetition penalty
  vLLM inherits from the model's generation_config.json (3.4× throughput at 256 users when removed). Measurement
  policy unchanged (default deployment, penalty on) for comparability with sessions 1–3; E14 adds a no-penalty twin.
- 23 Nov 2026 (later): the F1 mechanism was corrected after an offline test (engine + penalty, no front end)
  reproduced the collapse at batch 256 (345 vs 37 ms/step). Attributed to GPU memory spilling to host RAM under
  WSL's sysmem fallback (consistent, indirect evidence). Measurements are unchanged; interpretation changed.
- 23 Nov 2026 (afternoon): session 3 scored. H7 holds for TTFT-based SLOs, fails as registered for the p95 ≤ 5 s SLO
  (document capacity +39%); H8 holds (session 2: 13 ms eager floor at B = 1); H9 holds (bursty knee earlier).
  L512 expectation: in between (40.8 ms). Kingman (L2) scored in t23.
- 23 Nov 2026 (night): session 4 scored. H10 holds (7% throughput MdAPE), H11 holds (TP prefill 1.57 < 1.6; DP
  saturated 1.9–2.1 ≥ 1.8), H14 holds (JSQ 37 vs RR 30 users at p95 ≤ 5 s, disjoint CIs), H2 holds on the T4 with
  the 1.5B model. E10 not runnable on Turing. The frozen TP prediction (1.74–1.86 prefill, 1.54–1.68 decode) missed
  in opposite directions; with the measured link, prefill is predicted within 2% and decode is not (software α).

