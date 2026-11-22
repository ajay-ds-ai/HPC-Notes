**E13_attention_backend: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config          |   repeats | strict         | relaxed        | p95<=5s        | p95<=10s       |
|:----------------|----------:|:---------------|:---------------|:---------------|:---------------|
| flex-doc-load   |         3 | 2.2 [2.2, 2.2] | 5.2 [4.7, 5.5] | 1.3 [1.3, 1.3] | 3.5 [3.5, 3.5] |
| flex-isl1900    |         3 | >= 1           | >= 1           | >= 1           | >= 1           |
| flex-isl512     |         3 | >= 1           | >= 1           | >= 1           | >= 1           |
| triton-doc-load |         3 | 1.7 [1.7, 1.7] | 3.5 [3.5, 3.5] | 4.1 [4.1, 4.2] | >= 8           |
| triton-isl1900  |         3 | >= 1           | >= 1           | >= 1           | >= 1           |
| triton-isl512   |         3 | >= 1           | >= 1           | >= 1           | >= 1           |
