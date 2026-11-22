**First-principles sizing vs. what vLLM reports**

| Quantity                       | Derivation                             | First principles   | Observed             |
|:-------------------------------|:---------------------------------------|:-------------------|:---------------------|
| KV bytes per token             | 2 x 28 layers x 2 KV heads x 128 x 2 B | 28,672 B           | -                    |
| KV-cache capacity              | 8.56 GiB / 28,672 B                    | 320,564 tokens     | 320,736 (vLLM log)   |
| Weight bytes per decode step   | (non-embedding + LM head) x 2 B        | 3.09 GB            | -                    |
| Decode step floor (B=1)        | weights / 320 GB/s                     | 9.6 ms             | ~20 ms TPOT (1 user) |
| Decode intensity, B=1 / B=32   | FLOPs / bytes                          | 1.1 / 23.7 FLOP/B  | ridge 203 FLOP/B     |
| Sequences that fit (2,048 tok) | KV tokens / 2,048                      | 157                | 156.61x (vLLM log)   |
