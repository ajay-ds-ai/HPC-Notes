**L3_prefix_reuse: users per GPU under each SLO, 95% CI (bootstrap over repeats and requests)**

| config      |   repeats | strict            | relaxed   | p95<=5s   | p95<=10s   |
|:------------|----------:|:------------------|:----------|:----------|:-----------|
| OFF-reuse50 |         2 | 9.8 [9.1, 11.5]   | >= 16     | >= 16     | >= 16      |
| ON-reuse0   |         2 | 9.7 [8.2, 10.5]   | >= 16     | >= 16     | >= 16      |
| ON-reuse100 |         2 | >= 16             | >= 16     | >= 16     | >= 16      |
| ON-reuse50  |         2 | 12.2 [11.3, 14.6] | >= 16     | >= 16     | >= 16      |
