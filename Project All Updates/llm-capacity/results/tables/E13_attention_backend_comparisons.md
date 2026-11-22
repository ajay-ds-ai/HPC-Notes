**E13_attention_backend: throughput vs triton-isl512 (ratio, bootstrap CI, Hedges' g, Welch p)**

| config          | vs            |   level |   throughput_ratio | ratio_ci95   |   hedges_g |   p_welch | n   |
|:----------------|:--------------|--------:|-------------------:|:-------------|-----------:|----------:|:----|
| flex-doc-load   | triton-isl512 |       1 |               0.06 | [0.06, 0.06] |    -207.72 |         0 | 3/3 |
| flex-isl1900    | triton-isl512 |       1 |               0.26 | [0.26, 0.27] |    -115.01 |         0 | 3/3 |
| flex-isl512     | triton-isl512 |       1 |               0.91 | [0.91, 0.92] |     -13.86 |         0 | 3/3 |
| triton-doc-load | triton-isl512 |       1 |               0.09 | [0.09, 0.10] |    -199.88 |         0 | 3/3 |
| triton-isl1900  | triton-isl512 |       1 |               0.26 | [0.26, 0.26] |    -163.95 |         0 | 3/3 |
