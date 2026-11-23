**E8_open_loop: throughput vs poisson (ratio, bootstrap CI, Hedges' g, Welch p)**

| config     | vs      |   level |   throughput_ratio | ratio_ci95    |   hedges_g |   p_welch | n   |
|:-----------|:--------|--------:|-------------------:|:--------------|-----------:|----------:|:----|
| bursty-cv3 | poisson |     0.5 |               0.64 | [0.11, 1.11]  |      -0.74 |    0.3584 | 3/3 |
| bursty-cv3 | poisson |     1   |               0.99 | [0.54, 1.51]  |      -0.01 |    0.9843 | 3/3 |
| bursty-cv3 | poisson |     1.5 |               1.13 | [1.03, 1.22]  |       1.47 |    0.1193 | 3/3 |
| bursty-cv3 | poisson |     2   |               0.45 | [0.36, 0.55]  |      -2.96 |    0.0411 | 3/3 |
| bursty-cv3 | poisson |     2.5 |               1.28 | [0.33, 32.17] |       0.26 |    0.7113 | 3/3 |
| bursty-cv3 | poisson |     3   |               0.83 | [0.00, 2.19]  |      -0.13 |    0.8549 | 3/3 |
