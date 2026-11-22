**Users per T4 under each SLO (measured; '>=' = SLO never violated in the tested range). strict: TTFT p95 <= 1 s, TPOT <= 50 ms; relaxed: TTFT p95 <= 2 s, TPOT <= 100 ms; p95<=5s: end-to-end p95 <= 5 s; p95<=10s: end-to-end p95 <= 10 s**

| Workload                      | Levels   | strict   | relaxed   | p95<=5s   | p95<=10s   |
|:------------------------------|:---------|:---------|:----------|:----------|:-----------|
| Short chat                    | 1-40     | >= 40    | >= 40     | >= 40     | >= 40      |
| Shared system prompt          | 1-40     | >= 40    | >= 40     | >= 40     | >= 40      |
| Same doc, cache ON            | 1-40     | 26.5     | >= 40     | >= 40     | >= 40      |
| Same doc, cache OFF           | 2-32     | < 2      | 4.7       | 5.6       | 10.5       |
| Same doc, cache ON (ablation) | 2-32     | 28.9     | >= 32     | >= 32     | >= 32      |
| Unique docs                   | 1-80     | 2.7      | 4.6       | 3.1       | 7.4        |
