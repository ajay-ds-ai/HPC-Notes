**Baseline ladder on the RTX 3050 Ti laptop (Qwen2.5-0.5B, chat with 16-256-token answers, 2 repeats)**

| Server                               |   TPOT @1 (ms) |   req/s @16 |   TPOT @16 (ms) |   TTFT p95 @16 (s) | Users, p95<=10s   |
|:-------------------------------------|---------------:|------------:|----------------:|-------------------:|:------------------|
| HF, serial                           |           29   |        0.25 |            28.5 |              61.78 | 1.8 [1.7, 2.2]    |
| HF, static batch 16                  |           28.9 |        1.85 |            33.8 |               7.67 | 2.8 [2.2, 5.0]    |
| HF, static 16 + our CUDA graphs      |            9.5 |        5.55 |            11.9 |               2.59 | >= 16             |
| HF, our continuous batching + graphs |           16   |        6.02 |            20.6 |               0.08 | >= 16             |
| vLLM 0.19                            |            8.3 |        9.9  |            11.4 |               0.07 | >= 16             |
