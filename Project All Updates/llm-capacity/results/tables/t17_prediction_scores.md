**Frozen predictions vs measurement (T4): median absolute % error per experiment; blind = every repeat ran after the prediction was committed**

| Experiment         | Blind                         |   Config-levels |   Throughput MdAPE (%) |   p95 latency MdAPE (%) |   p95 TTFT MdAPE (%) |   TPOT MdAPE (%) |
|:-------------------|:------------------------------|----------------:|-----------------------:|------------------------:|---------------------:|-----------------:|
| E0_repro           | no (measured before freezing) |               6 |                    5.6 |                     3.1 |                 30.6 |              4.6 |
| E0_repro           | yes                           |               6 |                    7.2 |                     6.5 |                 25.9 |             10.5 |
| E11_two_gpus       | yes                           |               9 |                   32.7 |                     2.6 |                 27.8 |             14.1 |
| E3_prefix_reuse    | yes                           |              25 |                    8.2 |                     4.7 |                 29.6 |              8.5 |
| E4_chunked_prefill | yes                           |              15 |                    7.3 |                     5   |                 17.2 |             10.8 |
| E5_max_num_seqs    | yes                           |              12 |                    9.8 |                    11.9 |                 65.5 |             14.3 |
| E6_quantisation    | yes                           |               6 |                    6.1 |                     3.8 |                 33.5 |             10   |
| E7_cuda_graphs     | yes                           |               3 |                    5.9 |                    13.7 |                 27.9 |              7.7 |
| E8_open_loop       | yes                           |              12 |                   20.6 |                     9.1 |                 30.9 |              8   |
| E9_model_size      | yes                           |              14 |                    7   |                    11   |                 19.4 |             12.2 |
