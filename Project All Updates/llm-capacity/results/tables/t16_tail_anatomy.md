**What the p95 request is made of: first-token time, steady decode and stalls (gaps above 3x the request's median inter-token gap)**

| Case                                      |   Requests |   p95 latency (s) |   Tail: first token (s) |   Tail: steady decode (s) |   Tail: stalls (s) |   Stalls per tail request |   Median gap (ms) |
|:------------------------------------------|-----------:|------------------:|------------------------:|--------------------------:|-------------------:|--------------------------:|------------------:|
| Same doc, cache ON, 32 users              |        529 |              7.87 |                    0.29 |                      7.57 |               0.01 |                       0.5 |              55.9 |
| Same doc, cache OFF, 32 users             |        123 |             26.57 |                    3.08 |                     10.25 |              13.23 |                      23   |              59.1 |
| Unique docs, 8 users                      |        130 |              8.11 |                    2    |                      3.59 |               2.53 |                       5.1 |              26.2 |
| Chat, 32 users                            |       1156 |              6.65 |                    0.09 |                      6.56 |               0    |                       0.3 |              26.3 |
| Unique+shared docs, budget 512, 16 users  |        235 |             11.87 |                    2.49 |                      6.54 |               2.78 |                      27.9 |              35.1 |
| Unique+shared docs, budget 2048, 16 users |        228 |             10.83 |                    2.05 |                      5.05 |               3.9  |                       7.3 |              35.1 |
| Unique+shared docs, budget 8192, 16 users |        256 |             10.98 |                    3.21 |                      4.69 |               3.25 |                       2.5 |              35   |
