**E0_repro: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config                |   repeats | strict            | relaxed          | p95<=5s           | p95<=10s          |
|:----------------------|----------:|:------------------|:-----------------|:------------------|:------------------|
| aiperf-cacheON-unique |         3 | 1.5 [1.0, 1.8]    | 3.3 [2.2, 5.6]   | 3.7 [3.6, 3.8]    | >= 8              |
| aiperf-chat           |         3 | >= 32             | >= 32            | >= 32             | >= 32             |
| cacheOFF-reuse100     |         3 | < 2               | 12.3 [6.3, 12.4] | 3.9 [3.8, 4.0]    | 10.8 [10.5, 10.9] |
| cacheON-reuse100      |         3 | 26.1 [25.9, 26.4] | >= 32            | 15.8 [15.8, 16.1] | >= 32             |
| native-cacheON-unique |         3 | 1.7 [1.7, 1.7]    | 3.5 [3.5, 3.5]   | 4.1 [4.1, 4.1]    | >= 8              |
| native-chat           |         3 | >= 32             | >= 32            | >= 32             | >= 32             |
