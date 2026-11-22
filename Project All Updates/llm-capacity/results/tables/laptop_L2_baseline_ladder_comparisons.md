**L2_baseline_ladder: throughput vs hf-serial (ratio, bootstrap CI, Hedges' g, Welch p)**

| config             | vs        |   level |   throughput_ratio | ratio_ci95     |   hedges_g |   p_welch | n   |
|:-------------------|:----------|--------:|-------------------:|:---------------|-----------:|----------:|:----|
| hf-cb16-graphs     | hf-serial |       1 |               1.55 | [1.00, 3.00]   |       0.67 |    0.4371 | 2/2 |
| hf-cb16-graphs     | hf-serial |       4 |               4.85 | [3.88, 6.40]   |       9.04 |    0.0232 | 2/2 |
| hf-cb16-graphs     | hf-serial |      16 |              24.1  | [19.50, 31.00] |      18.13 |    0.0119 | 2/2 |
| hf-static16        | hf-serial |       1 |               0.82 | [0.50, 1.67]   |      -0.22 |    0.7582 | 2/2 |
| hf-static16        | hf-serial |       4 |               1.77 | [1.38, 2.40]   |       1.81 |    0.1578 | 2/2 |
| hf-static16        | hf-serial |      16 |               7.4  | [5.50, 10.25]  |       4.43 |    0.065  | 2/2 |
| hf-static16-graphs | hf-serial |       1 |               2.36 | [1.62, 4.33]   |       1.71 |    0.2048 | 2/2 |
| hf-static16-graphs | hf-serial |       4 |               5.31 | [4.00, 7.40]   |       5.49 |    0.0197 | 2/2 |
| hf-static16-graphs | hf-serial |      16 |              22.2  | [17.83, 28.75] |      14.69 |    0.017  | 2/2 |
| vllm               | hf-serial |       1 |               3.18 | [1.62, 7.33]   |       1.33 |    0.1792 | 2/2 |
| vllm               | hf-serial |       4 |              10.31 | [8.12, 13.80]  |      13.83 |    0.0025 | 2/2 |
| vllm               | hf-serial |      16 |              39.6  | [29.33, 55.00] |       5.01 |    0.0717 | 2/2 |
