**S0_smoke: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config         |   repeats | strict         | relaxed        | p95<=5s        | p95<=10s       |
|:---------------|----------:|:---------------|:---------------|:---------------|:---------------|
| hf-serial-chat |         1 | 1.3 [1.3, 1.3] | 1.5 [1.5, 1.5] | 1.3 [1.3, 1.3] | 2.7 [2.7, 2.7] |
| hf-static-chat |         1 | >= 4           | >= 4           | >= 4           | >= 4           |
| vllm-chat      |         1 | >= 4           | >= 4           | >= 4           | >= 4           |
| vllm-doc       |         1 | >= 2           | >= 2           | >= 2           | >= 2           |
