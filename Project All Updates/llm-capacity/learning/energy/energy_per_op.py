#!/usr/bin/env python3
"""N7: what a FLOP and a byte cost in energy (course W1-2: an off-chip access costs ~100x a FLOP).

The GPU's cumulative energy counter (NVML, millijoules) is read around ~10 s of each kernel running back to back:
  idle      nothing launched (the baseline power)
  gemm      FP16 tensor-core GEMM, 4096^3: compute-bound; 2 n^3 FLOPs per call
  dram read sum over a 512 MiB fp16 buffer (torch): one kernel, DRAM-bound reads
  reread    a Triton kernel whose instruction stream is identical in two runs; only its footprint differs:
            512 KiB (stays in L2) or 512 MiB (comes from DRAM). The energy difference per byte is purely where the
            bytes come from. (A first L2 test copied the small buffer with one launch per copy and measured launch
            overhead; a second summed a stride-0 view, whose reduction kernel spent its energy on arithmetic.)
Energy is read only at the start and end of each kernel's run: polling NVML inside the loop (a first version read
the SM clock every 10 calls) left the GPU idle part of the time under WSL and halved the measured rates.
For each: average power, clocks, the operations done, energy per operation in total and above idle (dynamic).

    python learning/energy/energy_per_op.py --out results/learning/n7_energy_laptop.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import pynvml
import torch
import triton
import triton.language as tl


@triton.jit
def reread(x_ptr, out_ptr, footprint, iters, P: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(iters):
        start = ((pid + i * P) * BLOCK) % footprint
        acc += tl.load(x_ptr + start + offs).to(tl.float32)
    tl.store(out_ptr + pid * BLOCK + offs, acc)


def measure(name, fn, ops_per_call, unit, seconds, h):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()  # size the batch of calls between syncs to ~0.5 s of work
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    per_sync = max(1, int(0.5 / ((time.perf_counter() - t) / 5)))
    calls = 0
    e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(per_sync):
            fn()
        calls += per_sync
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    joules = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1e3
    sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
    return {"kernel": name, "seconds": dt, "joules": joules, "avg_W": joules / dt, "ops": calls * ops_per_call,
            "unit": unit, "ops_per_s": calls * ops_per_call / dt, "sm_MHz_after": sm}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--l2-kib", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    n = 4096
    A = torch.randn(n, n, device="cuda", dtype=torch.float16)
    big = torch.ones(256 * 2 ** 20, dtype=torch.float16, device="cuda")  # 512 MiB
    small = torch.ones(a.l2_kib * 2 ** 9, dtype=torch.float16, device="cuda")  # a.l2_kib KiB
    reps = 1024
    small_rep = small.as_strided((reps, small.numel()), (0, 1))  # the same bytes, read `reps` times
    rows = []
    time.sleep(3)  # settle
    e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    time.sleep(a.seconds)
    idle_w = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1e3 / (time.perf_counter() - t0)
    rows.append({"kernel": "idle", "avg_W": idle_w, "seconds": a.seconds})
    P, BLOCK, iters = 1024, 1024, 256  # 1024 x 256 x 1024 fp16 = 512 MiB read per launch, whatever the footprint
    out = torch.empty(P * BLOCK, device="cuda")

    def rr(footprint_elems):
        return lambda: reread[(P,)](big, out, footprint_elems, iters, P=P, BLOCK=BLOCK)

    per_launch = P * BLOCK * iters * 2
    for name, fn, ops, unit in (("gemm fp16", lambda: A @ A, 2 * n ** 3, "FLOP"),
                                ("dram read", lambda: big.sum(), big.numel() * 2, "byte"),
                                ("reread 512MiB (DRAM)", rr(big.numel()), per_launch, "byte"),
                                ("reread 512KiB (L2)", rr(a.l2_kib * 2 ** 9), per_launch, "byte")):
        rows.append(measure(name, fn, ops, unit, a.seconds, h))
        time.sleep(2)
    df = pd.DataFrame(rows)
    df["pJ_per_op_total"] = 1e12 * df.joules / df.ops
    df["pJ_per_op_dynamic"] = 1e12 * (df.joules - idle_w * df.seconds) / df.ops
    df["device"] = torch.cuda.get_device_name()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["kernel", "avg_W", "ops_per_s", "unit", "sm_MHz_after", "pJ_per_op_total", "pJ_per_op_dynamic"]].round(3).to_string(index=False))
    g = df[df.kernel == "gemm fp16"].iloc[0]
    d = df[df.kernel == "dram read"].iloc[0]
    print(f"DRAM byte / FLOP energy (dynamic): {d.pJ_per_op_dynamic / g.pJ_per_op_dynamic:.0f}x; "
          f"per fp16 operand (2 bytes): {2 * d.pJ_per_op_dynamic / g.pJ_per_op_dynamic:.0f}x")


if __name__ == "__main__":
    main()
