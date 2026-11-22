**L2_baseline_ladder: throughput vs hf-serial (ratio, bootstrap CI, Hedges' g, Welch p)**

| config             | vs        |   level |   throughput_ratio | ratio_ci95     |   hedges_g |   p_welch | n   |
|:-------------------|:----------|--------:|-------------------:|:---------------|-----------:|----------:|:----|
| hf-cb16-graphs     | hf-serial |       1 |               0.75 | [0.60, 1.00]   |      -0.57 |    0.5    | 2/2 |
| hf-cb16-graphs     | hf-serial |       4 |               2    | [1.43, 3.00]   |       1.74 |    0.1096 | 2/2 |
| hf-cb16-graphs     | hf-serial |      16 |               8.2  | [6.50, 10.75]  |       9.2  |    0.0125 | 2/2 |
| hf-static16        | hf-serial |       1 |               1.12 | [0.80, 1.67]   |       0.26 |    0.7117 | 2/2 |
| hf-static16        | hf-serial |       4 |               1.82 | [1.29, 2.75]   |       1.43 |    0.1481 | 2/2 |
| hf-static16        | hf-serial |      16 |               6.9  | [5.17, 9.50]   |       4.63 |    0.0578 | 2/2 |
| hf-static16-graphs | hf-serial |       1 |               3.12 | [2.40, 4.33]   |       4.34 |    0.0372 | 2/2 |
| hf-static16-graphs | hf-serial |       4 |               5.36 | [3.86, 8.00]   |       4.7  |    0.0252 | 2/2 |
| hf-static16-graphs | hf-serial |      16 |              13.1  | [10.50, 17.00] |      12.84 |    0.0117 | 2/2 |
| vllm               | hf-serial |       1 |               4.38 | [2.60, 7.33]   |       1.67 |    0.1911 | 2/2 |
| vllm               | hf-serial |       4 |              12.18 | [9.29, 17.25]  |      14.06 |    0.0024 | 2/2 |
| vllm               | hf-serial |      16 |              39.6  | [29.33, 55.00] |       5.01 |    0.0717 | 2/2 |
