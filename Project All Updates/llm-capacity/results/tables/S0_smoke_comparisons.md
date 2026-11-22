**S0_smoke: throughput vs vllm-chat (ratio, bootstrap CI, Hedges' g, Welch p)**

| config         | vs        |   level |   throughput_ratio | ratio_ci95   |   hedges_g |   p_welch | n   |
|:---------------|:----------|--------:|-------------------:|:-------------|-----------:|----------:|:----|
| hf-serial-chat | vllm-chat |       1 |               0.5  | [0.50, 0.50] |        nan |       nan | 1/1 |
| hf-serial-chat | vllm-chat |       4 |               0.13 | [0.13, 0.13] |        nan |       nan | 1/1 |
| hf-static-chat | vllm-chat |       4 |               0.42 | [0.42, 0.42] |        nan |       nan | 1/1 |
