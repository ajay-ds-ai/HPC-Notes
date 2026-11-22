**L2_baseline_ladder: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config             |   repeats | strict         | relaxed        | p95<=5s        | p95<=10s       |
|:-------------------|----------:|:---------------|:---------------|:---------------|:---------------|
| hf-cb16-graphs     |         2 | >= 16          | >= 16          | >= 16          | >= 16          |
| hf-serial          |         2 | 1.2 [1.2, 1.2] | 1.4 [1.4, 1.5] | 1.0 [1.0, 1.1] | 1.8 [1.7, 2.2] |
| hf-static16        |         2 | 1.4 [1.4, 1.9] | 1.9 [1.8, 2.9] | < 1            | 2.8 [2.2, 5.0] |
| hf-static16-graphs |         2 | 2.4 [2.3, 2.6] | 4.0 [3.7, 6.5] | >= 16          | >= 16          |
| vllm               |         2 | >= 16          | >= 16          | >= 16          | >= 16          |
