**Universal Scalability Law fitted to every closed-loop throughput curve (sigma: contention, kappa: coherency; N* = sqrt((1-sigma)/kappa) is the load of peak throughput) and Karp-Flatt serial fraction**

| Platform   | Experiment           | Config                        | Levels   |   lambda (req/s) |   sigma |   kappa |   N* (peak) |   X max |   Fit error (%) | Karp-Flatt e (low -> high N)   |
|:-----------|:---------------------|:------------------------------|:---------|-----------------:|--------:|--------:|------------:|--------:|----------------:|:-------------------------------|
| T4         | E2_baseline_ladder   | hf-cb16-graphs-chat           | 1-32     |            0.074 |  0      | 0.00078 |          36 |    1.34 |             9.9 | -0.044 -> 0.028                |
| T4         | E2_baseline_ladder   | hf-cb16-graphs-doc            | 1-8      |            0.089 |  0      | 0.0056  |          13 |    0.62 |             1.4 | 0.000 -> 0.048                 |
| T4         | E2_baseline_ladder   | hf-serial-chat                | 1-32     |            0.289 |  1      | 0.00088 |           0 |    0.29 |             4.5 | 1.293 -> 0.976                 |
| T4         | E2_baseline_ladder   | hf-serial-doc                 | 1-8      |            0.244 |  0.9998 | 3.5e-05 |           3 |    0.24 |             0   | 1.000 -> 1.000                 |
| T4         | E2_baseline_ladder   | hf-static16-chat              | 1-32     |            0.244 |  0.1025 | 1.6e-17 |         inf |    2.38 |             9.6 | 0.223 -> 0.104                 |
| T4         | E2_baseline_ladder   | hf-static16-doc               | 1-8      |            0.244 |  0.1214 | 0.011   |           9 |    0.79 |             5.2 | 0.268 -> 0.219                 |
| T4         | E2_baseline_ladder   | hf-static16-graphs-chat       | 1-32     |            0.341 |  0.1776 | 0.00023 |          59 |    1.66 |             8.1 | 0.240 -> 0.194                 |
| T4         | E2_baseline_ladder   | hf-static16-graphs-doc        | 1-8      |            0.267 |  0.1117 | 0.021   |           7 |    0.74 |             2   | 0.203 -> 0.282                 |
| T4         | E2_baseline_ladder   | hf-static16-graphs2048v1-chat | 1-32     |            0.274 |  0.3334 | 0.0014  |          22 |    0.7  |             0.3 | 0.342 -> 0.378                 |
| T4         | E2_baseline_ladder   | hf-static16-graphs2048v1-doc  | 1-8      |            0.267 |  0.0608 | 0.034   |           5 |    0.7  |             3.3 | 0.203 -> 0.336                 |
| T4         | E2_baseline_ladder   | vllm-chat                     | 1-32     |            0.356 |  0      | 0.0003  |          57 |   10.3  |             4.8 | -0.071 -> 0.011                |
| T4         | E2_baseline_ladder   | vllm-doc                      | 1-8      |            0.311 |  0.0942 | 0.017   |           7 |    0.96 |             1.8 | 0.076 -> 0.226                 |
| T4         | E3_prefix_reuse      | OFF-reuse50                   | 2-32     |            0.347 |  0.2035 | 0.0043  |          14 |    1.1  |             2.1 | -                              |
| T4         | E3_prefix_reuse      | ON-reuse0                     | 2-32     |            0.35  |  0.2167 | 0.0039  |          14 |    1.08 |             2.1 | -                              |
| T4         | E3_prefix_reuse      | ON-reuse100                   | 2-32     |            0.435 |  0.0667 | 0.00021 |          67 |    4.61 |             0.8 | -                              |
| T4         | E3_prefix_reuse      | ON-reuse50                    | 2-32     |            0.397 |  0.1671 | 2.9e-05 |         169 |    2.24 |             1.7 | -                              |
| T4         | E3_prefix_reuse      | ON-reuse90                    | 2-32     |            0.434 |  0.0923 | 0.00033 |          53 |    3.43 |             3.3 | -                              |
| laptop     | L14_planner_mix      | doc0                          | 16-256   |            0.367 |  0      | 0.0004  |          50 |    9.3  |            25.4 | -                              |
| laptop     | L14_planner_mix      | doc20                         | 16-256   |            0.361 |  0      | 0.00052 |          44 |    8.05 |            20.2 | -                              |
| laptop     | L14_planner_mix      | doc50                         | 16-256   |            0.379 |  0      | 0.00079 |          36 |    6.86 |            20   | -                              |
| laptop     | L14b_quiet           | doc0                          | 16-256   |            0.386 |  0      | 0.00037 |          52 |   10.08 |            26.4 | -                              |
| laptop     | L14c_api_servers     | doc0-asc2                     | 16-256   |            0.381 |  0      | 0.00039 |          51 |    9.79 |            27.4 | -                              |
| laptop     | L14d_no_penalty      | doc0-nopenalty                | 16-256   |            0.349 |  0      | 0.00012 |          91 |   16.01 |             3.6 | -                              |
| laptop     | L15_planner_frontend | doc10                         | 16-256   |            0.53  |  0      | 0.00063 |          40 |   10.7  |            30.8 | -                              |
| laptop     | L15_planner_frontend | doc35                         | 16-256   |            0.465 |  0      | 0.00067 |          39 |    9.11 |             6.8 | -                              |
