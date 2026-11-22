# 7-minute talk + 3-minute viva (6 December 2026)

Budget: 8 slides, ~50 s each. One idea per slide, and every claim points to a figure. Practise against
a timer; at 7:00 the chair cuts you off. Figures are in `results/figures/` (PNG for slides).

| # | Time | Slide | Say (one breath each) | Visual |
|---|---|---|---|---|
| 1 | 0:00 | **How many users can one GPU serve?** | "Companies buy GPUs for internal chatbots by guesswork. We measured, explained and predicted the answer for one T4." | Title, one-line answer: *3–7 users for long documents, 40+ for chat, same GPU* |
| 2 | 0:40 | **Setup and baseline** | vLLM 0.33, Qwen2.5-1.5B FP16, Kaggle T4 (65 TFLOP/s, 320 GB/s, 70 W, no FlashAttention-2). Closed-loop users 1–80, four workloads. Weak baselines: own HF server, serial and static batching. | Table t1 (cut to 5 rows) |
| 3 | 1:30 | **Workload decides capacity** | Same GPU: short chat still scales at 40 users; unique 1,400-token documents plateau at 1.5 req/s from ~8 users. Past the knee, extra users only add waiting time. | f1 |
| 4 | 2:20 | **Why: prefill-bound, attention-heavy** | Engine log: 2k+ prompt tok/s vs < 150 generated. Roofline: decode memory-bound (1 FLOP/byte vs ridge 203); GEMMs at 23% of peak; attention ~56% of a long prefill at < 1 TFLOP/s, consistent with no FA2 on Turing. Profiling confirms or refutes this (H2). | f3 + f6 side by side |
| 5 | 3:10 | **Memory is not the limit** | KV formula 2·L·kv·d·b = 28,672 B/token, within 0.05% of vLLM. Memory fits ~210 long sequences; the SLO allows ~7. Sizing by memory is 30× wrong. | t7 as three big numbers |
| 6 | 4:00 | **Optimisation: prefix caching** | Repeated document: 1.9× at 2 users → 5.7× at 32. Per-token time 280 → 53 ms: prefill chunks stop stealing decode iterations. Best case; the reuse sweep shows the realistic middle. + E2–E8 headline if ready. | f2 |
| 7 | 4:50 | **Predicting capacity** | Per-iteration roofline simulator of continuous batching: calibrated on single-user runs plus two training runs, 4–15% error on five held-out runs. Calculator: memory ceiling vs latency ceiling for any workload. | f4 + one calculator line |
| 8 | 5:40 | **What we learned** | (1) Size by latency under the real prompt mix, not memory or peak tok/s. (2) Long prompts on T4: attention is the bottleneck. (3) Bounds caught our own mistakes: contaminated run, biased harness, wrong cost model. | 3 bullets + repo link |
| | 6:30 | buffer | | |

## Ownership (grading is individual; everyone presents)
Split the talk along the work tracks so each person presents what they built and can defend it:
- Track A (serving and optimisation): slides 2, 6.
- Track B (harness and profiling): slides 3, 4.
- Track C (model and analysis): slides 5, 7, 8.

## Viva: likely questions and crisp answers

**Method**
- *Why closed loop? Real users are open.* Closed loop models a fixed user population and is what "users per GPU" means. Open loop shows queue explosions it hides (Schroeder et al.), which is why E8 runs Poisson and bursty arrivals.
- *How do you know results aren't noise?* Three independent server restarts per config, shuffled order, Student-t CI, CV flagged above 5%, Welch test before claiming a difference. Kaggle variance is measured directly in E0.
- *Why requests/s and not tokens/s?* Tokens/s depends on answer length; the smoke test's answers ranged 60–104 tokens. The new harness fixes output length, so both agree.
- *Is the load generator the bottleneck?* One async process; Little's-law check per level (in-flight ≈ X·R) would expose client stalls; the client CPU is recorded.

**Physics**
- *Derive the KV size.* K and V × layers (28) × KV heads (2, GQA) × head dim (128) × 2 bytes = 28,672 B/token.
- *Why is decode memory-bound?* Each step streams 3.09 GB of weights for B tokens: about B FLOP per byte. The T4 ridge is 65 TFLOP/s ÷ 320 GB/s ≈ 203 FLOP/byte, so you need B ≈ 200 to become compute-bound.
- *Why does latency grow linearly past the knee?* Saturated server: X is fixed at 1/D, so by Little's law R = N/X. 16 users → 11.4 s predicted, 11.5 s measured.
- *Why did caching improve per-token time?* With chunked prefill, prompt chunks share iterations with decodes. Removing 1,500 tokens of prefill per request frees those iterations.
- *Why only 23% of peak for GEMMs?* 70 W power cap lowers clocks under load; the 65 TFLOP/s figure is at boost clock; FP16 accumulate paths; the clock log will quantify it.

**Model**
- *Isn't the simulator overfitted?* Five parameters, fitted on two runs plus two single-user points; tested on five runs it never saw. The failed versions are reported too.
- *Where does it fail?* TTFT under synchronised start (up to 36%), and short chat where only mean answer length was recorded.
- *Does it generalise?* Unknown until E9: predictions for 0.5B and 3B are frozen before those runs.

**Honesty**
- *What is NOT done?* Say it plainly: any experiment still marked pending. Then say what the bounds predict for it.
- *Biggest mistake?* Cache contamination: TTFT fell while load rose, which is impossible. Caught by a sanity check, fixed with per-run prompt salts.
