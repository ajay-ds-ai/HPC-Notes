**E1_calib_decode: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config    |   repeats | strict            | relaxed   | p95<=5s        | p95<=10s          |
|:----------|----------:|:------------------|:----------|:---------------|:------------------|
| ctx-1500  |         1 | 26.0 [25.9, 26.1] | >= 64     | 1.0 [1.0, 1.5] | 17.5 [17.4, 17.5] |
| ctx-short |         1 | >= 64             | >= 64     | < 1            | >= 64             |
