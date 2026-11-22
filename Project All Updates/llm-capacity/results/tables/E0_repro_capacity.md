**E0_repro: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config            |   repeats | strict            | relaxed          | p95<=5s           | p95<=10s          |
|:------------------|----------:|:------------------|:-----------------|:------------------|:------------------|
| cacheOFF-reuse100 |         3 | < 2               | 12.3 [6.3, 12.4] | 3.9 [3.9, 4.0]    | 10.8 [10.8, 10.9] |
| cacheON-reuse100  |         3 | 26.1 [25.9, 26.4] | >= 32            | 15.8 [15.8, 16.1] | >= 32             |
