**Fleet plan. peak active 10%, think 30 s, documents 20% of requests (50% shared), SLO strict (TTFT p95 <= 1 s, TPOT <= 50 ms), $0.35/GPU-h, replica efficiency 1.0, calibration calibration_legacy.json**

|   Employees |   Active at peak |   Users per T4 |   T4s needed |   USD / hour |   USD / M output tokens |
|------------:|-----------------:|---------------:|-------------:|-------------:|------------------------:|
|         100 |               10 |            134 |            1 |         0.35 |                    0.18 |
|         250 |               25 |            134 |            1 |         0.35 |                    0.18 |
|         500 |               50 |            134 |            1 |         0.35 |                    0.18 |
|        1000 |              100 |            134 |            1 |         0.35 |                    0.18 |
|        2500 |              250 |            134 |            2 |         0.7  |                    0.18 |
|        5000 |              500 |            134 |            4 |         1.4  |                    0.18 |
