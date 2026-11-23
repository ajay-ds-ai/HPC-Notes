#!/usr/bin/env python3
"""L5: what the PCIe link delivers, pinned vs pageable host memory, and how much copy/compute overlap hides.

  copy     host->device and device->host bandwidth for 1 MiB - 512 MiB buffers, from pageable and from pinned
           (page-locked) host memory. Only pinned memory can be DMA'd directly; pageable copies are staged.
           vLLM logs "Using pin_memory=False as WSL is detected", so the laptop runs without it.
  overlap  a 256 MiB pinned host->device copy and a GEMM of about the same duration, first one after the other on
           one stream, then on two streams. Overlap efficiency = (serial - overlapped) / min(copy, compute):
           1 = the shorter of the two fully hidden (the course's T = max(compute, comm) ideal), 0 = no overlap.

    python scripts/pcie_overlap.py --out results/local_rtx3050ti/pcie_overlap.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch


def timed(fn, reps=8, warmup=2) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for mib in (1, 8, 64, 512):
        n = mib * 2 ** 20
        dev = torch.empty(n, dtype=torch.uint8, device="cuda")
        for pinned in (False, True):
            try:
                host = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
            except RuntimeError as e:
                rows.append({"test": "copy", "MiB": mib, "pinned": pinned, "error": str(e)[:60]})
                continue
            h2d = timed(lambda: dev.copy_(host, non_blocking=pinned))
            d2h = timed(lambda: host.copy_(dev, non_blocking=pinned))
            rows.append({"test": "copy", "MiB": mib, "pinned": pinned, "h2d_GBps": n / h2d / 1e6, "d2h_GBps": n / d2h / 1e6})
            print(rows[-1], flush=True)
    # Overlap: size the GEMM so it takes about as long as the copy.
    n = 256 * 2 ** 20
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")
    t_copy = timed(lambda: dev.copy_(host, non_blocking=True))
    size = 1024
    while True:
        x = torch.randn(size, size, device="cuda", dtype=torch.float16)
        t_gemm = timed(lambda: x @ x)
        if t_gemm >= t_copy or size >= 8192:
            break
        size += 512
    s_copy, s_comp = torch.cuda.Stream(), torch.cuda.Stream()

    def serial():
        dev.copy_(host, non_blocking=True)
        x @ x

    def overlapped():
        cur = torch.cuda.current_stream()
        s_copy.wait_stream(cur)
        s_comp.wait_stream(cur)
        with torch.cuda.stream(s_copy):
            dev.copy_(host, non_blocking=True)
        with torch.cuda.stream(s_comp):
            x @ x
        cur.wait_stream(s_copy)
        cur.wait_stream(s_comp)

    t_ser, t_ovl = timed(serial), timed(overlapped)
    eff = (t_ser - t_ovl) / min(t_copy, t_gemm)
    rows.append({"test": "overlap", "MiB": 256, "pinned": True, "copy_ms": t_copy, "gemm_ms": t_gemm, "gemm_size": size,
                 "serial_ms": t_ser, "overlapped_ms": t_ovl, "overlap_efficiency": eff})
    print(rows[-1], flush=True)
    for r in rows:
        r["device"] = torch.cuda.get_device_name()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
