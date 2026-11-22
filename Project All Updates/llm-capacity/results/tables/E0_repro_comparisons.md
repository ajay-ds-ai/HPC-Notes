**E0_repro: throughput vs cacheON-reuse100 (ratio, bootstrap CI, Hedges' g, Welch p)**

| config            | vs               |   level |   throughput_ratio | ratio_ci95   |   hedges_g |   p_welch | n   |
|:------------------|:-----------------|--------:|-------------------:|:-------------|-----------:|----------:|:----|
| cacheOFF-reuse100 | cacheON-reuse100 |       2 |               0.72 | [0.68, 0.74] |      -7.65 |    0.0072 | 3/3 |
| cacheOFF-reuse100 | cacheON-reuse100 |       8 |               0.42 | [0.41, 0.42] |    -118.23 |    0      | 3/3 |
| cacheOFF-reuse100 | cacheON-reuse100 |      32 |               0.23 | [0.21, 0.25] |     -11.25 |    0.0032 | 3/3 |
