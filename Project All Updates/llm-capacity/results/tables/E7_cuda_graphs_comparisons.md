**E7_cuda_graphs: throughput vs graphs (ratio, bootstrap CI, Hedges' g, Welch p)**

| config   | vs     |   level |   throughput_ratio | ratio_ci95   |     hedges_g |   p_welch | n   |
|:---------|:-------|--------:|-------------------:|:-------------|-------------:|----------:|:----|
| eager    | graphs |       1 |               0.58 | [0.58, 0.58] |  -5.9168e+15 |    0      | 3/3 |
| eager    | graphs |       8 |               0.5  | [0.50, 0.50] | inf          |    0      | 3/3 |
| eager    | graphs |      32 |               0.69 | [0.68, 0.69] | -41.42       |    0.0001 | 3/3 |
