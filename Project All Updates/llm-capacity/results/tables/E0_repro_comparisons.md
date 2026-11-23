**E0_repro: throughput vs cacheON-reuse100 (ratio, bootstrap CI, Hedges' g, Welch p)**

| config                | vs               |   level |   throughput_ratio | ratio_ci95   |      hedges_g |   p_welch | n   |
|:----------------------|:-----------------|--------:|-------------------:|:-------------|--------------:|----------:|:----|
| aiperf-cacheON-unique | cacheON-reuse100 |       8 |               0.69 | [0.69, 0.69] |   -2.9584e+15 |    0      | 3/3 |
| aiperf-chat           | cacheON-reuse100 |       8 |               1.38 | [1.38, 1.38] |    1.849e+15  |    0      | 3/3 |
| aiperf-chat           | cacheON-reuse100 |      32 |               2.18 | [2.00, 2.29] |   17.3        |    0.0014 | 3/3 |
| cacheOFF-reuse100     | cacheON-reuse100 |       2 |               0.72 | [0.68, 0.74] |   -7.65       |    0.0072 | 3/3 |
| cacheOFF-reuse100     | cacheON-reuse100 |       8 |               0.42 | [0.41, 0.42] | -118.23       |    0      | 3/3 |
| cacheOFF-reuse100     | cacheON-reuse100 |      32 |               0.23 | [0.21, 0.25] |  -11.25       |    0.0032 | 3/3 |
| native-cacheON-unique | cacheON-reuse100 |       8 |               0.46 | [0.46, 0.46] |  inf          |    0      | 3/3 |
| native-chat           | cacheON-reuse100 |       8 |               1.58 | [1.58, 1.60] |   59.44       |    0.0001 | 3/3 |
| native-chat           | cacheON-reuse100 |      32 |               2.54 | [2.33, 2.67] |   22.64       |    0.0008 | 3/3 |
