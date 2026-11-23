**E2_baseline_ladder: throughput vs hf-serial-chat (ratio, bootstrap CI, Hedges' g, Welch p)**

| config                        | vs             |   level |   throughput_ratio | ratio_ci95     |   hedges_g |   p_welch | n   |
|:------------------------------|:---------------|--------:|-------------------:|:---------------|-----------:|----------:|:----|
| hf-cb16-graphs-chat           | hf-serial-chat |       1 |               0.26 | [0.21, 0.31]   |      -5.99 |    0.006  | 3/3 |
| hf-cb16-graphs-chat           | hf-serial-chat |       4 |               1.44 | [1.26, 1.63]   |       2.76 |    0.0157 | 3/3 |
| hf-cb16-graphs-chat           | hf-serial-chat |      16 |               4.57 | [4.14, 5.00]   |       8.99 |    0.0048 | 3/3 |
| hf-cb16-graphs-chat           | hf-serial-chat |      32 |               4.25 | [3.54, 4.94]   |      10.3  |    0.0004 | 3/3 |
| hf-cb16-graphs-chat-L512      | hf-serial-chat |       1 |               0.64 | [0.57, 0.76]   |      -2.89 |    0.0326 | 3/3 |
| hf-cb16-graphs-chat-L512      | hf-serial-chat |       4 |               3.03 | [2.68, 3.43]   |       7.18 |    0.0035 | 3/3 |
| hf-cb16-graphs-chat-L512      | hf-serial-chat |      16 |               9.24 | [8.77, 9.69]   |      31.5  |    0.0003 | 3/3 |
| hf-cb16-graphs-chat-L512      | hf-serial-chat |      32 |               8.75 | [7.29, 9.94]   |      22.64 |    0.0001 | 3/3 |
| hf-cb16-graphs-doc            | hf-serial-chat |       1 |               0.31 | [0.29, 0.36]   |      -5.88 |    0.0121 | 3/3 |
| hf-cb16-graphs-doc            | hf-serial-chat |       4 |               1.5  | [1.33, 1.60]   |       5.23 |    0.0153 | 3/3 |
| hf-serial-doc                 | hf-serial-chat |       1 |               0.85 | [0.79, 1.00]   |      -1.31 |    0.1835 | 3/3 |
| hf-serial-doc                 | hf-serial-chat |       4 |               1.03 | [0.92, 1.10]   |       0.33 |    0.6667 | 3/3 |
| hf-static16-chat              | hf-serial-chat |       1 |               0.85 | [0.71, 1.00]   |      -0.92 |    0.2302 | 3/3 |
| hf-static16-chat              | hf-serial-chat |       4 |               2.47 | [2.21, 2.70]   |      10.85 |    0.0001 | 3/3 |
| hf-static16-chat              | hf-serial-chat |      16 |               6.86 | [6.50, 7.25]   |      21.37 |    0.0007 | 3/3 |
| hf-static16-chat              | hf-serial-chat |      32 |               6.25 | [5.21, 7.11]   |      20.68 |    0      | 3/3 |
| hf-static16-doc               | hf-serial-chat |       1 |               0.85 | [0.79, 1.00]   |      -1.31 |    0.1835 | 3/3 |
| hf-static16-doc               | hf-serial-chat |       4 |               3    | [2.67, 3.20]   |      20.9  |    0.001  | 3/3 |
| hf-static16-graphs-chat       | hf-serial-chat |       1 |               1.18 | [1.00, 1.39]   |       0.97 |    0.2122 | 3/3 |
| hf-static16-graphs-chat       | hf-serial-chat |       4 |               3.34 | [3.00, 3.60]   |      21.91 |    0.0001 | 3/3 |
| hf-static16-graphs-chat       | hf-serial-chat |      16 |               6.16 | [5.51, 6.97]   |       7.84 |    0.0067 | 3/3 |
| hf-static16-graphs-chat       | hf-serial-chat |      32 |               5.25 | [4.38, 5.92]   |      22.21 |    0      | 3/3 |
| hf-static16-graphs-doc        | hf-serial-chat |       1 |               0.92 | [0.86, 1.09]   |      -0.65 |    0.4226 | 3/3 |
| hf-static16-graphs-doc        | hf-serial-chat |       4 |               2.94 | [2.65, 3.20]   |      14.32 |    0      | 3/3 |
| hf-static16-graphs2048v1-chat | hf-serial-chat |       1 |               0.95 | [0.86, 1.12]   |      -0.41 |    0.5813 | 3/3 |
| hf-static16-graphs2048v1-chat | hf-serial-chat |       4 |               2.28 | [2.06, 2.47]   |      11.98 |    0.0004 | 3/3 |
| hf-static16-graphs2048v1-chat | hf-serial-chat |      16 |               2.54 | [2.34, 2.75]   |       8.33 |    0.0041 | 3/3 |
| hf-static16-graphs2048v1-chat | hf-serial-chat |      32 |               2.33 | [1.94, 2.78]   |       4.67 |    0.0037 | 3/3 |
| hf-static16-graphs2048v1-doc  | hf-serial-chat |       1 |               0.92 | [0.86, 1.09]   |      -0.65 |    0.4226 | 3/3 |
| hf-static16-graphs2048v1-doc  | hf-serial-chat |       4 |               3    | [2.67, 3.20]   |      20.9  |    0.001  | 3/3 |
| vllm-chat                     | hf-serial-chat |       1 |               1.23 | [1.07, 1.45]   |       1.39 |    0.1012 | 3/3 |
| vllm-chat                     | hf-serial-chat |       4 |               7.63 | [6.83, 8.20]   |      48.96 |    0      | 3/3 |
| vllm-chat                     | hf-serial-chat |      16 |              20.92 | [19.76, 22.14] |      22.59 |    0.0008 | 3/3 |
| vllm-chat                     | hf-serial-chat |      32 |              28.9  | [24.08, 32.92] |      26.12 |    0.0005 | 3/3 |
| vllm-doc                      | hf-serial-chat |       1 |               1.08 | [1.00, 1.27]   |       0.65 |    0.4226 | 3/3 |
| vllm-doc                      | hf-serial-chat |       4 |               3.44 | [3.06, 3.73]   |      18.01 |    0      | 3/3 |
