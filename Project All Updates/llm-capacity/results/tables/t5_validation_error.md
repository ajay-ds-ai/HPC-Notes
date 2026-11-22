**Median absolute % error of the simulator per run**

| Split   | Run                      |   MdAPE rps |   MdAPE lat_p50 |   MdAPE ttft_p50 |   MdAPE tpot |
|:--------|:-------------------------|------------:|----------------:|-----------------:|-------------:|
| holdout | ablation_long_prefix_OFF |         8.8 |             9.8 |             17.2 |          7.4 |
| holdout | kaggle_t4_long           |         4.2 |             3.9 |             35.5 |          4.7 |
| holdout | kaggle_t4_longunique2    |         5.1 |             7.8 |              5.9 |          3.3 |
| holdout | kaggle_t4_longunique_low |         5.6 |             8.9 |              0.4 |          2.3 |
| holdout | kaggle_t4_shared         |        14.9 |            12.2 |             11.8 |         10.5 |
| train   | ablation_long_prefix_ON  |         4   |             4.9 |             12.7 |          6   |
| train   | kaggle_t4_short          |        16.8 |            14.7 |              6   |         12.2 |
