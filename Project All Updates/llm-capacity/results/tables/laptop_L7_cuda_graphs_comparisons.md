**L7_cuda_graphs: throughput vs graphs (ratio, bootstrap CI, Hedges' g, Welch p)**

| config   | vs     |   level |   throughput_ratio | ratio_ci95   |   hedges_g |   p_welch | n   |
|:---------|:-------|--------:|-------------------:|:-------------|-----------:|----------:|:----|
| eager    | graphs |       1 |               0.46 | [0.45, 0.47] |     -12    |    0.0303 | 2/2 |
| eager    | graphs |       8 |               0.51 | [0.48, 0.54] |      -4.79 |    0.0757 | 2/2 |
| eager    | graphs |      32 |               0.76 | [0.67, 0.86] |      -1.53 |    0.1873 | 2/2 |
