#!/usr/bin/env python3
"""M5: make one GPU a straggler by time-sharing it with a matrix-multiply loop at a given duty cycle.

    CUDA_VISIBLE_DEVICES=1 python scripts/gpu_burn.py --duty 0.5     # busy 50% of every 20 ms period, forever

The GPU time-slices between this process and vLLM, so the replica on it serves more slowly; how much is measured
(the router's per-replica counters and the replica's own throughput), not assumed.
"""
import argparse
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--duty", type=float, default=0.5)
ap.add_argument("--period-ms", type=float, default=20.0)
a = ap.parse_args()
x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
while True:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.duty * a.period_ms / 1e3:
        x @ x
        torch.cuda.synchronize()
    time.sleep(max(0.0, (1 - a.duty) * a.period_ms / 1e3))
