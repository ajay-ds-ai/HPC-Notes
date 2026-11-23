**Why served chat collapses on the laptop, one variable at a time (0.5B, vLLM 0.19; n = running streams)**

| Case                                                | req/s @128   | ms/iter @128 (n)   | req/s @256   | ms/iter @256 (n)   | Busiest core @256 (%)   |
|:----------------------------------------------------|:-------------|:-------------------|:-------------|:-------------------|:------------------------|
| L14: as first run                                   | 9.25         | 81 (107)           | 2.78         | 515 (248)          | -                       |
| L14b: quiet machine                                 | 10.83        | 72 (105)           | 3.08         | 466 (248)          | 98                      |
| L14c: + 2 API servers                               | 11.37        | 71 (103)           | 2.92         | 468 (247)          | 95                      |
| L14d: no inherited penalty                          | 14.05        | 54 (101)           | 10.48        | 171 (233)          | 86                      |
| L14e: penalty, our sparse kernel                    | 13.02        | 55 (101)           | 9.32         | 194 (234)          | 95                      |
| Offline engine, no penalty (batch = n)              | -            | 19 (128)           | -            | 37 (256)           | -                       |
| Offline engine, penalty 1.1 (batch = n)             | -            | 29 (128)           | -            | 345 (256)          | -                       |
| Offline engine, penalty 1.1, our kernel (batch = n) | -            | 18 (128)           | -            | 35 (256)           | -                       |
