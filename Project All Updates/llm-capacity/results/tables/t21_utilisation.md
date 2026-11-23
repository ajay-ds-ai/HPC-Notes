**Model FLOPs utilisation (MFU) and model bandwidth utilisation (MBU) of the serving engine per load level, against the datasheet and the measured ceilings (NaN: not yet measured)**

| Case                     |   Users |   Running |   Model TFLOP/s |   MFU % (datasheet) |   MFU % (measured) |   Model GB/s |   MBU % (datasheet) |   MBU % (measured) |
|:-------------------------|--------:|----------:|----------------:|--------------------:|-------------------:|-------------:|--------------------:|-------------------:|
| T4 chat                  |       1 |       1   |            0.14 |                 0.2 |              nan   |          140 |                43.7 |              nan   |
| T4 chat                  |       4 |       4   |            0.76 |                 1.2 |              nan   |          191 |                59.6 |              nan   |
| T4 chat                  |      16 |      15.8 |            2.44 |                 3.8 |              nan   |          155 |                48.5 |              nan   |
| T4 chat                  |      32 |      31.5 |            3.69 |                 5.7 |              nan   |          120 |                37.5 |              nan   |
| T4 docs, unique          |       2 |       1.6 |            2.49 |                 3.8 |              nan   |          146 |                45.5 |              nan   |
| T4 docs, unique          |       4 |       3.5 |            3.55 |                 5.5 |              nan   |           99 |                30.8 |              nan   |
| T4 docs, unique          |       8 |       7.1 |            4.43 |                 6.8 |              nan   |           65 |                20.3 |              nan   |
| T4 docs, unique          |      16 |      14.6 |            4.87 |                 7.5 |              nan   |           46 |                14.3 |              nan   |
| T4 docs, unique          |      32 |      29.4 |            5.42 |                 8.3 |              nan   |           27 |                 8.3 |              nan   |
| T4 docs, 100% reuse      |       2 |       2   |            0.32 |                 0.5 |              nan   |          167 |                52.1 |              nan   |
| T4 docs, 100% reuse      |       4 |       3.9 |            0.57 |                 0.9 |              nan   |          155 |                48.5 |              nan   |
| T4 docs, 100% reuse      |       8 |       7.9 |            0.9  |                 1.4 |              nan   |          129 |                40.4 |              nan   |
| T4 docs, 100% reuse      |      16 |      15.7 |            1.32 |                 2   |              nan   |          103 |                32.3 |              nan   |
| T4 docs, 100% reuse      |      32 |      31.2 |            1.56 |                 2.4 |              nan   |           78 |                24.3 |              nan   |
| Laptop chat, penalty off |      16 |       5.7 |            0.61 |                 4   |                3.4 |          123 |                64   |               67.1 |
| Laptop chat, penalty off |      32 |      12.2 |            1.2  |                 7.9 |                6.8 |          114 |                59.4 |               62.3 |
| Laptop chat, penalty off |      64 |      32.3 |            1.89 |                12.4 |               10.7 |           70 |                36.3 |               38.1 |
| Laptop chat, penalty off |     128 |     100.9 |            1.64 |                10.8 |                9.3 |           22 |                11.2 |               11.7 |
| Laptop chat, penalty off |     256 |     233.3 |            1.21 |                 8   |                6.8 |            8 |                 4.2 |                4.4 |
