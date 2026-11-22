**Model-predicted steady-state users per T4 (ramp-up and drain excluded)**

| Workload              |   Max req/s | strict   | relaxed   | p95<=5s   | p95<=10s   |
|:----------------------|------------:|:---------|:----------|:----------|:-----------|
| Unique 1,408-tok docs |        1.48 | 2.8      | 13.6      | 2.8       | 8.1        |
| Same doc, cache OFF   |        1.38 | 1.5      | 3.1       | 5.5       | 12.6       |
| Same doc, cache ON    |       10.02 | 28.6     | 72.7      | 46.8      | 106.3      |
| Short chat            |       41.57 | >= 128   | >= 128    | >= 128    | >= 128     |
