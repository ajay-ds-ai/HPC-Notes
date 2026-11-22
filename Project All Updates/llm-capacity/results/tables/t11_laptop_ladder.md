**Baseline ladder on the RTX 3050 Ti laptop (Qwen2.5-0.5B, chat with 16-256-token answers, 2 repeats)**

| Server                          |   TPOT @1 (ms) |   req/s @16 |   TPOT @16 (ms) |   TTFT p95 @16 (s) | Users, p95<=10s   |
|:--------------------------------|---------------:|------------:|----------------:|-------------------:|:------------------|
| HF, serial                      |           30.6 |        0.25 |            30.8 |              63.08 | 1.7 [1.6, 2.2]    |
| HF, static batch 16             |           30   |        1.72 |            36.9 |               8.3  | 2.4 [2.2, 3.2]    |
| HF, static 16 + our CUDA graphs |            9.5 |        3.28 |            20.1 |               4.5  | >= 16             |
| vLLM 0.19                       |            8.3 |        9.9  |            11.4 |               0.07 | >= 16             |
