**L1_calib_decode: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config    |   repeats | strict   | relaxed   | p95<=5s           | p95<=10s   |
|:----------|----------:|:---------|:----------|:------------------|:-----------|
| ctx-1500  |         1 | >= 64    | >= 64     | 19.2 [19.1, 19.4] | >= 64      |
| ctx-short |         1 | >= 64    | >= 64     | 42.8 [42.8, 42.8] | >= 64      |
