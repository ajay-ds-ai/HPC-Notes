**L2_baseline_ladder: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config             |   repeats | strict         | relaxed        | p95<=5s        | p95<=10s       |
|:-------------------|----------:|:---------------|:---------------|:---------------|:---------------|
| hf-serial          |         2 | 1.2 [1.2, 1.2] | 1.4 [1.4, 1.5] | < 1            | 1.7 [1.6, 2.1] |
| hf-static16        |         2 | 1.4 [1.3, 1.7] | 1.8 [1.7, 2.4] | < 1            | 2.4 [2.2, 3.0] |
| hf-static16-graphs |         2 | 2.2 [2.2, 2.4] | 3.6 [3.4, 4.1] | 5.5 [3.9, 7.1] | >= 16          |
| vllm               |         2 | >= 16          | >= 16          | >= 16          | >= 16          |
