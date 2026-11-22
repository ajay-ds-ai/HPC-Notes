**Power, clocks and energy efficiency (active GPU only)**

| Platform    | Server                              |   Users |   Power (W) |   SM clock (MHz) | Power-capped   |   J / output token |   Tokens / J |
|:------------|:------------------------------------|--------:|------------:|-----------------:|:---------------|-------------------:|-------------:|
| T4          | vLLM, chat                          |       1 |        68   |             1020 | 100%           |              1.062 |         0.94 |
| T4          | vLLM, chat                          |       4 |        67.8 |             1164 | 100%           |              0.279 |         3.59 |
| T4          | HF serial, chat                     |       1 |        65   |             1589 | 9%             |              2.032 |         0.49 |
| T4          | HF serial, chat                     |       4 |        65.8 |             1580 | 47%            |              2.057 |         0.49 |
| RTX 3050 Ti | HF serial                           |      16 |        29   |             1607 | 0%             |              0.951 |         1.05 |
| RTX 3050 Ti | HF static 16                        |      16 |        36.4 |             1822 | 0%             |              0.147 |         6.81 |
| RTX 3050 Ti | HF static + our graphs              |      16 |        63.5 |             1918 | 5%             |              0.088 |        11.43 |
| RTX 3050 Ti | HF our continuous batching + graphs |      16 |        56.4 |             1920 | 0%             |              0.072 |        13.88 |
| RTX 3050 Ti | vLLM                                |      16 |        64.9 |             1898 | 52%            |              0.048 |        21.04 |
