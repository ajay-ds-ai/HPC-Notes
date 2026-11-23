**E6_quantisation: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config    |   repeats | strict         | relaxed        | p95<=5s        | p95<=10s   |
|:----------|----------:|:---------------|:---------------|:---------------|:-----------|
| awq-chat  |         3 | >= 64          | >= 64          | >= 64          | >= 64      |
| awq-doc   |         3 | 1.6 [1.6, 1.6] | 3.3 [3.3, 3.3] | 5.3 [5.1, 5.3] | >= 8       |
| fp16-chat |         3 | >= 64          | >= 64          | >= 64          | >= 64      |
| fp16-doc  |         3 | 1.7 [1.7, 1.7] | 3.3 [3.3, 3.4] | 3.8 [3.4, 3.9] | >= 8       |
