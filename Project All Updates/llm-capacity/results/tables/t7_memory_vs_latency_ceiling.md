**Memory says hundreds of users fit; the latency SLO says single digits for long prompts**

| Workload              |   Tokens per sequence | KV-memory ceiling (users)   | p95 <= 10 s ceiling (users)   |
|:----------------------|----------------------:|:----------------------------|:------------------------------|
| Unique 1,408-tok docs |                  1508 | 212                         | 7.4                           |
| Same doc, cache OFF   |                  1607 | 199                         | 10.5                          |
| Short chat            |                   122 | 2,628                       | >= 40                         |
