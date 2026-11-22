**Same vLLM server, two independent load generators (laptop, Qwen2.5-0.5B, chat, 64-token answers)**

| Harness               |   Users |   req/s |   TTFT p50 (ms) |   TPOT (ms) |   p50 latency (s) |   In flight (Little) |
|:----------------------|--------:|--------:|----------------:|------------:|------------------:|---------------------:|
| Ours (capbench)       |       1 |    1.85 |            19.9 |        8.67 |             0.567 |                 1.03 |
| Ours (capbench)       |       8 |   13.35 |            42.2 |        9.14 |             0.617 |                 8.06 |
| AIPerf, defaults      |       1 |    1.45 |            23.9 |        9.28 |             0.603 |                 0.92 |
| AIPerf, defaults      |       8 |    9.2  |            51.1 |       10.92 |             0.736 |                 7.32 |
| AIPerf, temperature 0 |       1 |    1.45 |            22.3 |        9.06 |             0.589 |                 0.92 |
| AIPerf, temperature 0 |       8 |   10    |            49.3 |        9.94 |             0.663 |                 7.31 |
