**Model FLOPs utilisation (MFU) and model bandwidth utilisation (MBU) of the serving engine per load level, against the datasheet and the measured ceilings (NaN: not yet measured)**

| Case                     |   Users |   Running |   Model TFLOP/s |   MFU % (datasheet) |   MFU % (measured) |   Model GB/s |   MBU % (datasheet) |   MBU % (measured) |
|:-------------------------|--------:|----------:|----------------:|--------------------:|-------------------:|-------------:|--------------------:|-------------------:|
| T4 chat                  |       1 |       1   |            0.14 |                 0.2 |                0.6 |          140 |                43.7 |               51.3 |
| T4 chat                  |       4 |       4   |            0.76 |                 1.2 |                3.3 |          191 |                59.6 |               69.8 |
| T4 chat                  |      16 |      15.8 |            2.44 |                 3.8 |               10.5 |          155 |                48.5 |               56.8 |
| T4 chat                  |      32 |      31.5 |            3.69 |                 5.7 |               15.9 |          120 |                37.5 |               43.9 |
| T4 docs, unique          |       2 |       1.6 |            2.49 |                 3.8 |               10.7 |          146 |                45.5 |               53.3 |
| T4 docs, unique          |       4 |       3.5 |            3.55 |                 5.5 |               15.3 |           99 |                30.8 |               36.1 |
| T4 docs, unique          |       8 |       7.1 |            4.43 |                 6.8 |               19.1 |           65 |                20.3 |               23.8 |
| T4 docs, unique          |      16 |      14.6 |            4.87 |                 7.5 |               21   |           46 |                14.3 |               16.7 |
| T4 docs, unique          |      32 |      29.4 |            5.42 |                 8.3 |               23.4 |           27 |                 8.3 |                9.8 |
| T4 docs, 100% reuse      |       2 |       2   |            0.32 |                 0.5 |                1.4 |          167 |                52.1 |               61   |
| T4 docs, 100% reuse      |       4 |       3.9 |            0.57 |                 0.9 |                2.5 |          155 |                48.5 |               56.9 |
| T4 docs, 100% reuse      |       8 |       7.9 |            0.9  |                 1.4 |                3.9 |          129 |                40.4 |               47.3 |
| T4 docs, 100% reuse      |      16 |      15.7 |            1.32 |                 2   |                5.7 |          103 |                32.3 |               37.9 |
| T4 docs, 100% reuse      |      32 |      31.2 |            1.56 |                 2.4 |                6.7 |           78 |                24.3 |               28.4 |
| Laptop chat, penalty off |      16 |       5.7 |            0.61 |                 4   |                3.5 |          123 |                64   |               66.9 |
| Laptop chat, penalty off |      32 |      12.2 |            1.2  |                 7.9 |                6.9 |          114 |                59.4 |               62.1 |
| Laptop chat, penalty off |      64 |      32.3 |            1.89 |                12.4 |               10.9 |           70 |                36.3 |               38   |
| Laptop chat, penalty off |     128 |     100.9 |            1.64 |                10.8 |                9.5 |           22 |                11.2 |               11.7 |
| Laptop chat, penalty off |     256 |     233.3 |            1.21 |                 8   |                7   |            8 |                 4.2 |                4.4 |
