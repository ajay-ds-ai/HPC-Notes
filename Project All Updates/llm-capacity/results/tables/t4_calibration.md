**Calibrated engine cost model (training RMSLE 0.182)**

| Parameter   | Meaning                              | Fitted value   | Physical interpretation              |
|:------------|:-------------------------------------|:---------------|:-------------------------------------|
| c1          | prefill linear layers per token      | 177 us         | 14.8 TFLOP/s = 23% of peak           |
| c2          | attention per token x attended token | 316 ns         | 56% of a 1,408-token prefill         |
| t_w         | weight-streaming floor per iteration | 18.4 ms        | 52% of 320 GB/s                      |
| a           | fixed per-iteration overhead         | 0.00 ms        | not separable from t_w in these data |
| b1          | decode KV read per context token     | 701 ns         | 41 GB/s effective = 13% of peak      |
| o           | client/HTTP overhead                 | 27 ms          | -                                    |
