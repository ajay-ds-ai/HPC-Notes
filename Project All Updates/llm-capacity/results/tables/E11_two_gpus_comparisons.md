**E11_two_gpus: throughput vs single-doc (ratio, bootstrap CI, Hedges' g, Welch p)**

| config       | vs         |   level |   throughput_ratio | ratio_ci95     |   hedges_g |   p_welch | n   |
|:-------------|:-----------|--------:|-------------------:|:---------------|-----------:|----------:|:----|
| dp2-jsq-chat | single-doc |      16 |               5.99 | [5.83, 6.23]   |      26.85 |    0.0006 | 3/3 |
| dp2-jsq-chat | single-doc |      32 |              12.98 | [12.78, 13.13] |     161.17 |    0      | 3/3 |
| dp2-jsq-doc  | single-doc |       1 |               1    | [1.00, 1.00]   |       0    |    1      | 3/3 |
| dp2-jsq-doc  | single-doc |       4 |               1.3  | [1.30, 1.30]   |     inf    |    0      | 3/3 |
| dp2-jsq-doc  | single-doc |       8 |               1.74 | [1.70, 1.78]   |      32.01 |    0      | 3/3 |
| dp2-jsq-doc  | single-doc |      16 |               1.67 | [1.64, 1.70]   |      23.79 |    0.0002 | 3/3 |
| dp2-jsq-doc  | single-doc |      32 |               2.5  | [2.46, 2.52]   |      87.76 |    0      | 3/3 |
| dp2-rr-chat  | single-doc |      16 |               5.91 | [5.73, 6.05]   |      34.16 |    0.0003 | 3/3 |
| dp2-rr-chat  | single-doc |      32 |              11.95 | [11.77, 12.14] |      87.03 |    0      | 3/3 |
| dp2-rr-doc   | single-doc |       1 |               0.96 | [0.94, 1.00]   |      -1.31 |    0.1835 | 3/3 |
| dp2-rr-doc   | single-doc |       4 |               1.29 | [1.28, 1.30]   |      22.86 |    0.0008 | 3/3 |
| dp2-rr-doc   | single-doc |       8 |               1.71 | [1.67, 1.76]   |      19.42 |    0      | 3/3 |
| dp2-rr-doc   | single-doc |      16 |               1.76 | [1.71, 1.83]   |      13.51 |    0.0017 | 3/3 |
| dp2-rr-doc   | single-doc |      32 |               2.46 | [2.41, 2.52]   |      32.47 |    0.0002 | 3/3 |
| single-chat  | single-doc |      16 |               5.31 | [5.21, 5.41]   |      45.22 |    0.0002 | 3/3 |
| single-chat  | single-doc |      32 |               9.49 | [9.28, 9.67]   |      53.54 |    0.0001 | 3/3 |
| tp2-chat     | single-doc |      16 |               7.54 | [7.44, 7.62]   |     140.24 |    0      | 3/3 |
| tp2-chat     | single-doc |      32 |              14.13 | [13.88, 14.40] |      65.35 |    0.0001 | 3/3 |
| tp2-doc      | single-doc |       1 |               1.73 | [1.69, 1.75]   |      22.86 |    0.0008 | 3/3 |
| tp2-doc      | single-doc |       4 |               1.5  | [1.50, 1.50]   |     inf    |    0      | 3/3 |
| tp2-doc      | single-doc |       8 |               1.64 | [1.60, 1.67]   |      31.68 |    0.0004 | 3/3 |
| tp2-doc      | single-doc |      16 |               1.66 | [1.62, 1.69]   |      20.86 |    0.0003 | 3/3 |
| tp2-doc      | single-doc |      32 |               2.25 | [2.22, 2.29]   |      46.45 |    0      | 3/3 |
