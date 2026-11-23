**E6_quantisation: throughput vs fp16-chat (ratio, bootstrap CI, Hedges' g, Welch p)**

| config   | vs        |   level |   throughput_ratio | ratio_ci95   |   hedges_g |   p_welch | n   |
|:---------|:----------|--------:|-------------------:|:-------------|-----------:|----------:|:----|
| awq-chat | fp16-chat |       1 |               2.47 | [2.47, 2.47] |     inf    |         0 | 3/3 |
| awq-chat | fp16-chat |      16 |               1.67 | [1.67, 1.68] |     169.14 |         0 | 3/3 |
| awq-chat | fp16-chat |      64 |               1.3  | [1.30, 1.30] |     375.59 |         0 | 3/3 |
| awq-doc  | fp16-chat |       1 |               1.41 | [1.41, 1.41] |     inf    |         0 | 3/3 |
| fp16-doc | fp16-chat |       1 |               0.88 | [0.88, 0.88] |     inf    |         0 | 3/3 |
