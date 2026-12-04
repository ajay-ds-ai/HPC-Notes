# Viva preparation guide: LLM serving capacity on GPUs

A teaching guide for the presentation (7 minutes) and the viva (3 minutes of questions) on 6 December 2026.
It assumes you know the course but not this project. Read it top to bottom once, then use the question bank
and the self-test until you can answer without looking.

**How to use it**

- **Alone:** Part 1 (the story), Part 2 (concepts), Part 3 (method), Part 4 (results); then Part 6 (question bank)
  out loud; then Part 9 (self-test).
- **With a coding agent:** point it at `viva/TUTOR.md`. It teaches, quizzes and runs a mock viva using only this
  repository as its source, citing files.
- **Numbers:** every number here comes from `JOURNAL.md`, `report/report.tex` or `results/`. If a number in this guide
  and the report ever disagree, the report and the raw results win.

**A three-day plan**

| Day | Do | Done when |
|---|---|---|
| 1 | Parts 1–3; Part 7 (numbers) twice | You can tell the 60-second story and draw the roofline from memory |
| 2 | Parts 4–5; Part 6 sections A–D out loud | You can explain the spill story without notes |
| 3 | Part 6 sections E–G; Part 8; mock viva with `TUTOR.md` | Two mock vivas with no answer over ~45 seconds |

---

## Part 1. The project in 60 seconds

**Question.** How many users can one GPU serve an internal chatbot to, under a latency target? Published benchmarks
report peak throughput; a buyer needs users within a service-level objective (SLO).

**Setup.** vLLM serving Qwen2.5-1.5B on NVIDIA T4s (Kaggle), and an RTX 3050 Ti laptop GPU (0.5B model) for fast
iteration. SLOs: strict (p95 time to first token ≤ 1 s, time per output token ≤ 50 ms) and relaxed (2 s, 100 ms), plus
p95 latency ≤ 5 s and ≤ 10 s.

**Method.** Measure (closed- and open-loop load tests, three repeats, bootstrap confidence intervals), model from first
principles (roofline, a per-iteration cost model, an iteration-level simulator, queueing theory), and **predict blind**:
predictions were committed to git before each Kaggle session, so the timestamps prove they came first.

**Findings, in one breath.**
1. Prompts decide capacity, not users: chat scales past 100 users, unique long documents allow 3–7.
2. Blind predictions held to 6–10% throughput error on closed-loop experiments.
3. Small models are launch-bound; CUDA graphs fix it.
4. A collapse that looked like the CPU was GPU memory spilling to host RAM, triggered by a sampling penalty vLLM
   silently inherits; our own sparse Triton kernel removed it.
5. Datasheets mislead: the power-capped T4 sustains 23 of its 65 TFLOP/s.
6. On PCIe-connected GPUs, scale out (replicas) rather than up (tensor parallelism).
7. Plan fleets by the share of long, unshared prompts, and as a range, not a single number.

---

## Part 2. Concepts you must be able to teach

Each concept: the idea in plain words, the equation, our number, and the question an examiner will ask.

### 2.1 How an LLM serves a request

- **Prefill** reads the whole prompt in one forward pass: big matrix multiplies, many tokens at once, compute-bound.
  Measured by **TTFT** (time to first token).
- **Decode** generates one token per step for every running request. Each step must read *all the weights*
  (3.09 GB for the 1.5B model in FP16), whatever the batch size: memory-bound. Measured by **TPOT** (time per output
  token, also called ITL, inter-token latency).
- **KV cache:** each token's attention keys and values are kept so they are not recomputed.
  Bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes per value = 2 × 28 × 2 × 128 × 2 = **28,672 B**
  for Qwen2.5-1.5B. Our first-principles KV capacity matched vLLM's own log within 0.05%.
- **Continuous batching** (Orca): requests join and leave the running batch at every step, instead of waiting for the
  whole batch to finish (static batching, which suffers head-of-line blocking).
- **Paged attention** (vLLM): the KV cache is allocated in fixed blocks (16 tokens), like virtual-memory pages, so no
  request reserves memory for its maximum length.
- **Prefix caching:** requests that share a prompt prefix (the same document) reuse its KV blocks and skip that prefill.
- **Chunked prefill:** a long prompt is split across iterations under a token budget, so decode steps are not starved.

*Examiner:* "Why is decode memory-bound?" Each step reads every weight once to produce one token per request: at batch
1 that is about 1 FLOP per byte, against a T4 ridge point of 203 FLOP/byte.

### 2.2 The roofline and measured ceilings

- Attainable performance = min(peak FLOP/s, bandwidth × arithmetic intensity). The **ridge point** is peak/bandwidth:
  T4 65 TFLOP/s ÷ 320 GB/s ≈ **203 FLOP/byte**.
- **Ceilings below the roof:** what the hardware actually sustains. We measured them (`scripts/ceilings.py`):
  T4 **23.2 TFLOP/s** FP16 GEMM (power cap: 70 W) and 273 of 320 GB/s; laptop 17.7 TFLOP/s (above the 15.2 we had
  assumed) and 183 of 192 GB/s.
- **The batch-size lever:** a decode GEMM's arithmetic intensity grows with batch size; on the laptop it reaches the
  compute roof only at batch 256–512.
- **MFU / MBU:** model FLOPs utilisation (useful FLOPs ÷ peak) for compute; model bandwidth utilisation (useful bytes ÷
  peak bandwidth) for decode. Serving MFU on the T4 never exceeds 8% of the datasheet (23% of the measured peak); chat
  decode MBU is 44–60%.

*See it:* open `viva/roofline_batching.html` in a browser. Drag the batch size and watch a decode step climb the
T4 roofline; the kitchen picture (chef = compute, truck = memory) shows which one is the limit.

*Examiner:* "Your prefill is at 25% of peak. Isn't that bad?" Against the datasheet, yes; against the 23.2 TFLOP/s the
power-capped T4 can actually sustain, it is 69%.

### 2.3 Queueing and capacity

- **Little's law:** N = X · R (users in system = throughput × response time). Used to check the harness (AIPerf kept only
  7.3 of 8 requests in flight, which explains its lower throughput).
- **Closed vs open loop:** closed = fixed users who wait for answers (and think); open = requests arrive at a rate
  regardless. Open-loop overload can make throughput *fall* (all arrivals admitted, all decode slowly).
- **Operational bounds / MVA:** past the knee, latency ≈ N / X_max. Our exact load-dependent mean-value analysis predicted
  laptop throughput within 9.7% and mean latency within 9.1%.
- **Kingman's formula:** Wq ≈ (ca² + cs²)/2 · ρ/(1−ρ) · s. Burstiness (ca) multiplies waiting. Predicted bursty (CV 3)
  arrivals would wait 5.5× longer than Poisson at equal load; we measured ~4×.
- **Universal Scalability Law (USL):** X(N) = λN / (1 + σ(N−1) + κN(N−1)). σ = contention, κ = coherency (a cost that
  makes throughput fall past N* = √((1−σ)/κ)). Prefix reuse cut σ from 0.22 to 0.07 and moved the peak from 14 to 67 users.
- **Shortest-job-first:** serving short requests first minimises mean waiting but starves long ones.

### 2.4 Parallelism and scaling

- **Amdahl:** S(p) = 1 / (s + (1−s)/p). **Gustafson:** scale the problem with p. **Karp–Flatt:** the experimentally
  determined serial fraction e = (1/S − 1/p)/(1 − 1/p); rising e means overhead grows with p.
- **Strong vs weak scaling:** same load on more GPUs vs proportionally more load.
- **Tensor parallelism (TP):** split each layer across GPUs; needs an all-reduce per layer (latency-bound for decode).
  **Data parallelism (DP):** independent replicas behind a router. **Pipeline parallelism (PP):** split layers into
  stages; the bubble is (p−1)/(m+p−1) with m micro-batches.
- **Ring all-reduce and the α–β model:** t = 2(p−1)α + 2(p−1)/p · n/β. Measured on the two T4s: α = 47 µs per step,
  β = 3.9 GB/s, because the GPUs talk through the PCIe host bridge (topology PHB).
- **ZeRO / FSDP:** shard optimiser state (stage 1), gradients (2), parameters (3) across data-parallel ranks.

### 2.5 Memory hierarchy, kernels and the CPU side

- **Launch overhead:** a small model's decode step is ~1,260 tiny kernels. Launched one by one from Python, the GPU is busy
  18% of the time; replayed from a **CUDA graph**, 89%.
- **Coalescing:** a warp's loads are served in 32-byte sectors. Reading fp32 with stride s gave 178 / 89 / 46 / 23 GB/s for
  s = 1, 2, 4, 8, then flat.
- **Kernel fusion:** element-wise chains are memory-bound; fusing them saves bytes (at large sizes, exactly the byte ratio)
  and launches (at small sizes).
- **FlashAttention:** wins by moving fewer bytes, not fewer FLOPs. At 4,096 tokens: 36× faster than the unfused kernel, with
  300× less working memory. The T4 has no FlashAttention kernel.
- **Memory hierarchy (CPU):** L1 0.9 ns, L2 3 ns, L3 10–13 ns, DRAM 107–180 ns; the DRAM step came at 8 MB, the TLB's reach.
- **Energy:** 4.2 pJ per FP16 FLOP, 274 pJ per DRAM byte, 66 pJ per L2 byte on the laptop: one fp16 operand from DRAM costs
  ~120 FLOPs.

### 2.6 Numbers and formats

- **FP16** has a narrow exponent range: gradients underflow (45% of our fp32 gradient values fall below fp16's smallest
  normal number). **Loss scaling** shifts them up. **BF16** has fp32's range. **FP32 master weights** keep small updates
  from rounding away (pure fp16 lost 21.5% of weight updates per step at a fine-tuning learning rate).
- **AWQ INT4** weights stream a quarter of the bytes: single-user decode 2.5× faster, but perplexity rose 22% on our checks.

---

## Part 3. Method and rigour

This is what makes the work "research grade". Expect at least one question here.

1. **Pre-registered hypotheses** (`PROTOCOL.md`): each with a falsification criterion, written before the data.
2. **Blind predictions:** before each Kaggle session, the simulator's predictions were committed; `scripts/score_predictions.py`
   only counts a prediction as blind if every repeat started after the commit.
3. **Repeats and uncertainty:** three repeats per configuration; bootstrap confidence intervals over repeats and requests;
   T4 run-to-run variation is small (repeat CVs of a few percent), the laptop's larger.
4. **One variable at a time:** every diagnosis below is a chain of single-variable tests.
5. **First-principles bounds:** every measurement is checked against a bound (roofline, Little's law, KV capacity). The
   bounds caught a contaminated run (TTFT falling while load rose: impossible), a biased harness (ramp-up counted as
   throughput) and a wrong cost model.
6. **The journal keeps the mistakes.** Several first measurements measured the *instrument*, not the hardware: a
   dependent add chain capping bandwidth, a `volatile` accumulator, a compiler that interchanged our loops, NVML polling
   that idled the GPU, oversubscribed BLAS threads in MPI, a 4 GB array that spilled. Each was caught because a result
   did not match a written prediction.

**Two lines to say in the viva:** "Every prediction was committed to git before its data existed." "When a prediction
failed, we kept the failure and found out why."

---

## Part 4. Results by theme

For each: the claim, the numbers, the mechanism, how we know, and the caveat.

### 4.1 Workload decides capacity
- **Claim:** prompt length and reuse, not user count, decide capacity.
- **Numbers:** chat scales past 100 users; unique 1,500-token documents: 3–7 users within a 5–10 s p95, although the KV
  cache could hold ~210. Prefix caching: 1.9–5.7× throughput when requests share a document. Reuse sweep at 32 users:
  0.95 / 2.06 / 3.27 / 4.27 req/s at 0 / 50 / 90 / 100% reuse (nonlinear, H4 holds).
- **Mechanism:** long unique prompts make the GPU prefill-bound; reuse removes prefill.
- **Caveat:** synthetic prompts; real reuse rates vary.

### 4.2 The model and blind prediction
- **Claim:** a per-iteration roofline model predicts capacity.
- **Model:** t_iteration = a + max(T·c1, t_w) + Σ prefill attention + Σ decode KV reads; a simulator steps vLLM's
  scheduler with it.
- **Numbers:** blind closed-loop throughput error 6–10% (p95 latency 4–14%, TPOT 8–14%); p95 TTFT is the weak spot
  (17–66%). Transfer: recalibrated on a second GPU within 13%; to other model sizes, by architecture alone, within 7%.
- **Caveat:** open-loop overload is harder (21%); queueing tails are hard to predict.

### 4.3 Launch overhead and CUDA graphs
- **Numbers:** eager decode 1,260 launches per step, GPU busy 18%; our CUDA-graph decoder: 29 launch calls, 89% busy.
  On the T4 the graph decoder cut single-user TPOT from 28.6 to 20.8 ms (faster than vLLM's 22.7). vLLM without its own
  graphs loses 31–50% throughput.
- **Mechanism:** the weight stream (17.5 ms per step) bounds the gain at 1.64× on the T4.

### 4.4 The detective story (Part 5 tells it in full)
- Laptop chat collapsed at 256 users: not the CPU, but GPU memory spilling to host RAM (24× slower kernels, at PCIe speed),
  triggered by an inherited repetition penalty. Our sparse Triton kernel: 345 → 35 ms per step, identical tokens;
  served 3.1 → 9.3 req/s.

### 4.5 Measured ceilings
- T4: 23.2 of 65 TFLOP/s sustained (power cap), 273 of 320 GB/s; BF16 10× slower than FP16 (no BF16 tensor cores); odd
  matrix sizes −31%. Attention on the T4: 10–12% of prefill with a fused kernel, 51–57% unfused, and the T4 runs the
  unfused path (H2 holds).

### 4.6 Two GPUs: scale out, not up
- Two replicas: 1.9–2.1× throughput, weak-scaling efficiency 0.95–1.03. Tensor parallelism: 1.57× faster first token,
  1.84× faster decode for one request, but chat efficiency falls to 0.65 under load. Chat within 10 s p95: 95 users on
  one GPU, 142 with TP, 182–190 with two replicas. Join-shortest-queue beat round-robin (37 vs 30 users at 5 s p95).
- **The link:** 3.9 GB/s through the host bridge. With it, the model predicts TP prefill within 2% but not decode: vLLM's
  custom all-reduce inside CUDA graphs avoids the Python-level latency our benchmark measured.

### 4.7 Other measured trade-offs
- **Chunked prefill:** smaller budgets halve p95 TTFT (5.0 → 2.6 s) but raise per-token time and cost 8% throughput;
  waiting moves from before the first token to between tokens.
- **Admission cap:** fewer running requests = faster tokens, longer queues (cap 8: 17 ms TPOT, 34 s TTFT at 128 users).
- **INT4 (AWQ):** 2.5× faster single-user decode; first-token capacity on documents unchanged; perplexity +22%.
- **Open loop:** throughput saturates near 1.4 req/s and then falls; bursty arrivals reach the latency knee earlier.
- **Shortest-job-first:** mean latency −22 to −47%, long answers' p95 3–10 s → 11–52 s.
- **Planner:** on the T4 the GPU-only planner was within 4–34% (laptop 1.7–2.7× off, because of the spill).

---

## Part 5. The detective story, step by step

Tell it like this; it is the strongest part of the viva.

1. **Symptom.** On the laptop, chat throughput *fell* as load rose: 13.8 req/s at 64 users, 3.1 at 256. GPU power dropped
   to 39 W. A falling throughput curve means thrashing.
2. **First hypothesis: the CPU front end.** It fitted: a CPU log showed one core at 92–98%.
3. **Ruling things out.** Our load generator used under 20% of a core. A quiet machine changed little (10–20%). Two
   API-server processes changed nothing.
4. **Profile.** A sampling profiler (py-spy) put 73% of vLLM's engine loop in a function that only runs for a sampling
   penalty. vLLM silently inherits Qwen's `repetition_penalty: 1.1` from the model's config. Turning it off: 3.4× throughput.
5. **The decisive test.** The *offline* engine (no HTTP, no client, no API server) with the penalty: 345 ms per step at batch
   256 vs 37 ms without. So the cliff is in the GPU engine, not the CPU. The first hypothesis was wrong.
6. **Mechanism.** The penalty builds two dense [requests × 152k vocabulary] histograms per step. On a 4 GB card under WSL,
   the driver's "system memory fallback" puts allocations that do not fit into host RAM instead of failing. Proof: the card
   accepted 7.2 GiB of allocations, and the same kernel ran 48 ms on a spilled tensor vs 2 ms in VRAM (24×), at the measured
   PCIe speed. On the Linux T4 the same allocation fails with out-of-memory, and the penalty costs nothing.
7. **The fix.** A sparse, fused Triton kernel that touches only the tokens each request has seen: 56× faster, 160× less
   memory, identical tokens; 345 → 35 ms per step; served 3.1 → 9.3 req/s.

**Lessons to state:** throughput that falls with load is thrashing; test one variable at a time; the offline test removed
a whole layer of suspects at once; and the original diagnosis is kept in the report because the correction is the method.

---

## Part 6. Question bank

Answer each in 20–40 seconds. Key numbers in bold. "Probe" is the likely follow-up.

### A. Basics
1. **What did you measure, and why not just tokens/s?** Users within an SLO, because buyers need concurrency at a latency,
   and tokens/s rewards configurations that make users wait. *Probe:* which SLOs? Strict (TTFT p95 ≤ 1 s, TPOT ≤ 50 ms),
   relaxed (2 s, 100 ms), p95 ≤ 5 / 10 s.
2. **Why is decode memory-bound?** Each step reads all **3.09 GB** of weights to produce one token per request: ~1 FLOP/byte
   at batch 1 vs a ridge of **203**.
3. **What is the KV cache, and how big is it per token?** Stored keys and values; **28,672 B** per token for the 1.5B
   (2 × 28 layers × 2 KV heads × 128 × 2 bytes). Matched vLLM within 0.05%.
4. **What is continuous batching and why does it matter?** Requests join and leave every step; avoids head-of-line
   blocking. Our own continuous batcher cut p95 TTFT 32× vs static batching on the laptop.
5. **Why a T4?** Kaggle provides it, it is a realistic cheap inference GPU, and its limits (no FlashAttention, no BF16,
   a 70 W cap, PCIe-only multi-GPU) make the bottlenecks visible.

### B. Method
6. **How do you know your predictions weren't fitted to the results?** Committed to git before each session; the scoring
   script counts a prediction as blind only if every repeat started after the commit.
7. **How many repeats, and how noisy?** Three per configuration with bootstrap CIs; T4 repeats vary by a few percent; the
   laptop more, so laptop results are reported separately.
8. **What is the simulator?** An iteration-level replay of vLLM's scheduler (chunked prefill, budgets, prefix cache) with
   a per-iteration roofline cost: a + max(T·c1, t_w) + prefill attention + decode KV reads.
9. **How accurate is it?** Blind closed-loop throughput **6–10%**; p95 TTFT **17–66%** (tails are hard); another GPU **13%**;
   other model sizes **7%**.
10. **What was your biggest methodological mistake?** Diagnosing the CPU before testing the offline engine; also several
    "measured the instrument" mistakes (Part 3). We kept them in the journal.

### C. Bottlenecks and models
11. **What limits long-document serving on the T4?** Prefill, and within it attention: **51–57%** of prefill time with the
    unfused kernel the T4 uses, vs **10–12%** fused. No FlashAttention on Turing.
12. **Why is your prefill only 25% of peak?** The datasheet's 65 TFLOP/s is unreachable under the 70 W cap; measured ceiling
    **23.2 TFLOP/s**; we are at **69%** of it.
13. **What did USL tell you?** Reuse cuts contention σ **0.22 → 0.07** and moves the peak from **14 to 67** users; the inherited
    penalty showed up as a coherency term.
14. **What does Kingman's formula predict, and did it hold?** Burstiness multiplies waiting by (ca² + cs²)/(1 + cs²): predicted
    **5.5×**, measured **~4×**; it over-predicts absolute waits at high load because a batching engine is not a single server.
15. **What is MBU and what was yours?** Useful bytes ÷ peak bandwidth: **44–60%** for chat decode on the T4.

### D. Optimisations
16. **What did CUDA graphs buy, and why not more?** Single-user TPOT **28.6 → 20.8 ms** on the T4; bounded at **1.64×** by
    the 17.5 ms weight stream.
17. **What did your batch buckets do?** Decode only the occupied slots. On the laptop only **8–10%**, because there a step
    costs the same for 1 row as for 16; a model fitted on the laptop predicted the served gain within a point. On the T4,
    where rows are expensive, it is being tested.
18. **Is prefix caching free?** With no reuse, caching on vs off differed by under 2%.
19. **What does chunked prefill trade?** First-token waiting for per-token stalls: p95 TTFT **5.0 → 2.6 s**, mean TPOT up,
    throughput −8%.
20. **Would you deploy INT4?** For chat latency yes (**2.5×** faster decode), but perplexity **+22%** and only **30%** of greedy
    answers identical: only with a task-level quality check.
21. **What did your fused kernels save?** 368 of 1,261 kernels per decode step, **−7%** step time in a CUDA graph, the full byte
    ratio at prefill sizes (RMSNorm **6.5×**).

### E. The spill story
22. **Why did throughput fall as load rose?** GPU memory spilling to host RAM under WSL, triggered by the inherited penalty's
    dense histograms; kernels ran **24×** slower at PCIe speed.
23. **How did you rule out the CPU?** Load generator **< 20%** of a core; a quiet machine and two API servers changed little;
    the offline engine (no CPU front end) still collapsed (**345 vs 37 ms** per step).
24. **How do you know it was spill and not something else?** Direct test: **7.2 GiB** allocated on a 4 GiB card; the same kernel
    **48 vs 2 ms**; the spilled kernel's rate equals the measured PCIe bandwidth; the Linux T4 refuses the allocation.
25. **Does this affect your T4 results?** No: the T4 cannot spill, and with or without the penalty its throughput was the same
    (**17.1 vs 17.0** req/s at 128 users). All vLLM numbers include the default penalty, as a default deployment would.

### F. Scaling and communication
26. **TP or replicas on two T4s?** Replicas for throughput (**1.9–2.1×**, chat 95 → 190 users); TP only to shorten single
    requests (**1.57×** first token).
27. **Why does TP decode scale better than your model predicted?** Our measured α (**95 µs** per all-reduce) is Python-level NCCL
    latency; vLLM uses its own all-reduce inside CUDA graphs. Bandwidth transfers from a microbenchmark; latency depends on the
    software path.
28. **Why is the link so slow?** **3.9 GB/s**: the two T4s connect through the PCIe host bridge (nvidia-smi topo: PHB), not
    peer-to-peer; P2P on or off made no difference.
29. **What did the MPI experiments show?** Recursive doubling wins small messages, Rabenseifner large ones; the default choice
    was **3–5×** slower for small messages; a send-before-receive exchange deadlocks above the **4,096-byte** eager limit.
30. **What is the critical batch size and what was yours?** The batch beyond which more examples per step stop reducing steps.
    Ours: **~81 sequences** (10.4k tokens) for a small GPT on the course notes; MFU rose **4.7 → 34.7%** with batch.

### G. Limitations and next steps
31. **What are the main threats to validity?** Synthetic prompts; a single model family; Kaggle VMs with 4 vCPUs; the laptop's
    WSL quirks; one repeat for some laptop studies; p95 TTFT prediction error.
32. **Your planner was 2.7× off on the laptop. Why trust it?** The miss was diagnosed (spill); on the T4 it was within **4–34%**;
    it is presented as a range with the instruction to measure the serving path on the target machine.
33. **What would you do with more time?** Real traffic traces; a T4 trace of vLLM's own kernels; FP8 KV cache on a GPU that
    supports it; speculative decoding results; the residual 3–5× serving overhead on the laptop without the penalty.
34. **What would you tell an organisation buying GPUs?** Size by the share of long, unshared prompts; measure on the target
    machine; plan with a range; check benchmarks for hidden caching (AIPerf's "unique" prompts hit the cache **45%** of the
    time).
35. **What did this course teach you that the project used?** The roofline with measured ceilings, MFU/MBU, USL and
    Karp–Flatt, Kingman and Little, the α–β model and ring all-reduce, profiling patterns, coalescing, fusion and the energy
    cost of data movement (see `results/tables/t22_course_map.md`).

### Adversarial questions (practise calm, short answers)
- **"Isn't this just running vLLM with different flags?"** No: we built and verified our own servers (graph decoder,
  continuous batcher, batch buckets), our own kernels (sparse penalty, fused RMSNorm), a simulator and planner, and
  predicted results before measuring them.
- **"Your laptop numbers are WSL artefacts."** Some were, and we proved which: the spill test and the T4 control
  separate them. Laptop and T4 results are never mixed.
- **"Why should I believe a simulator?"** Because it was scored blind: committed before the data, 6–10% throughput error.

---

## Part 7. Numbers to memorise

| Topic | Number |
|---|---|
| KV per token (1.5B) | 28,672 B |
| T4 ridge point | 203 FLOP/byte |
| T4 sustained FP16 | 23.2 of 65 TFLOP/s (70 W cap) |
| T4 / laptop bandwidth | 273 of 320 / 183 of 192 GB/s |
| Users: chat vs unique docs | 100+ vs 3–7 |
| Prefix caching gain | 1.9–5.7× |
| Blind throughput error | 6–10% |
| Other GPU / other model sizes | 13% / 7% |
| Graph decoder (T4, 1 user) | 28.6 → 20.8 ms per token |
| Eager vs graph busy | 18% vs 89% |
| Spill | 24× slower kernel; 7.2 GiB on a 4 GiB card |
| Penalty cliff / fix | 345 → 35 ms per step |
| Attention share (T4 prefill) | 51–57% unfused vs 10–12% fused |
| Replicas vs TP | 1.9–2.1× vs 1.57× (first token) |
| T4 link | 3.9 GB/s, α 47 µs per ring step |
| Kingman burstiness | predicted 5.5×, measured ~4× |
| Critical batch | ~81 sequences |
| Energy | 4.2 pJ/FLOP, 274 pJ/DRAM byte, 66 pJ/L2 byte |

---

## Part 8. Honest weaknesses (say these before an examiner does)

- p95 TTFT predictions are weak (17–66% error): queueing tails depend on arrival details the model averages.
- The laptop runs under WSL2 with a 4 GB GPU; we found and proved one artefact (spill) and report laptop numbers separately.
- Several laptop studies have one repeat.
- The workload is synthetic (salted prompts, fixed or uniform answer lengths); a real trace could shift the numbers.
- Our CUDA-graph and batching servers are teaching implementations, not production systems.
- Some open points remain: the laptop's residual serving overhead without the penalty; why the laptop's attention reads
  fewer bytes than the masked cache implies.

---

## Part 9. Self-test

Answer without looking, then check against Parts 2–7.

1. Write the KV-bytes-per-token formula and evaluate it for Qwen2.5-1.5B.
2. Draw the roofline for the T4 with both the datasheet and the measured ceiling; place decode at batch 1.
3. State Little's law and use it to explain AIPerf's lower throughput.
4. Why can throughput fall as load rises? Give two mechanisms from this project.
5. Write the USL and say what σ and κ mean; what did prefix reuse do to them?
6. Kingman's formula: what does burstiness multiply, and what did we measure?
7. Ring all-reduce cost in α–β form; why did decode TP beat the prediction?
8. Pipeline bubble formula; what limits it at large m?
9. Give the three energy numbers and the ratio per fp16 operand.
10. Tell the spill story in under 90 seconds.
11. Why did batch buckets help little on the laptop, and what predicts where they help?
12. What would you change first if you had another month?

---

## Part 10. Glossary

- **TTFT / TPOT / ITL:** time to first token / per output token / between tokens.
- **SLO:** service-level objective, here a latency target per percentile.
- **Prefill / decode:** reading the prompt / generating tokens.
- **KV cache:** stored attention keys and values.
- **Continuous batching / paged attention / prefix caching / chunked prefill:** see 2.1.
- **Roofline, ridge point, MFU, MBU:** see 2.2.
- **USL, Karp–Flatt, Kingman, MVA, Little's law:** see 2.3–2.4.
- **TP / DP / PP / ZeRO / FSDP:** tensor, data, pipeline parallelism; sharded data parallelism.
- **CUDA graph:** a recorded sequence of kernels replayed with one launch.
- **Coalescing:** a warp's adjacent threads reading adjacent addresses.
- **Spill / sysmem fallback:** the Windows/WSL driver backing GPU allocations with host RAM.
- **AWQ:** activation-aware 4-bit weight quantisation.

---

## Part 11. Where things are

| You want | Look at |
|---|---|
| The report | `report/report.tex` (PDF: `report/report.pdf`) |
| What happened, day by day, including mistakes | `JOURNAL.md` |
| Hypotheses and their verdicts | `PROTOCOL.md` |
| Every table and figure | `results/tables/`, `results/figures/` (regenerate: `bash scripts/rebuild_all.sh`) |
| Course concept → evidence map | `results/tables/t22_course_map.md` |
| Talk slides (v1) | `slides/v1_greyscale/` |
| Learning experiments (CPU, MPI, training, energy) | `learning/` |
