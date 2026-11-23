**Kingman's formula vs measured first-token waiting on the T4 (predictions frozen: frozen_20261123T115103_kingman_E8.csv)**

| Arrivals   |   Rate (req/s) |   rho |   TTFT mean, measured (s) |   TTFT mean, Kingman (s) |   Wait measured (s) |   Wait Kingman (s) |
|:-----------|---------------:|------:|--------------------------:|-------------------------:|--------------------:|-------------------:|
| poisson    |            0.5 |  0.22 |                      0.42 |                     0.42 |                0.12 |               0.11 |
| poisson    |            1   |  0.45 |                      0.53 |                     0.62 |                0.22 |               0.32 |
| poisson    |            1.5 |  0.67 |                      0.81 |                     1.1  |                0.5  |               0.8  |
| poisson    |            2   |  0.89 |                      1.28 |                     3.58 |                0.97 |               3.28 |
| poisson    |            2.5 |  1.12 |                      1.65 |                   inf    |              nan    |             inf    |
| poisson    |            3   |  1.34 |                      3.89 |                   inf    |              nan    |             inf    |
| bursty-cv3 |            0.5 |  0.22 |                      0.75 |                     0.93 |                0.45 |               0.63 |
| bursty-cv3 |            1   |  0.45 |                      2.98 |                     2.06 |                2.67 |               1.76 |
| bursty-cv3 |            1.5 |  0.67 |                      2.27 |                     4.72 |                1.96 |               4.42 |
| bursty-cv3 |            2   |  0.89 |                      4.2  |                    18.47 |                3.89 |              18.16 |
| bursty-cv3 |            2.5 |  1.12 |                      9.61 |                   inf    |              nan    |             inf    |
| bursty-cv3 |            3   |  1.34 |                     11.41 |                   inf    |              nan    |             inf    |
