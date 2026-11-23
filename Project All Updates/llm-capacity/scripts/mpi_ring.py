#!/usr/bin/env python3
"""L4: ring all-reduce written by hand with MPI point-to-point, against MPI_Allreduce (course Weeks 9-11).

  ring     reduce-scatter (p-1 steps) then all-gather (p-1 steps); each step sends one chunk right and receives
           one from the left with MPI_Sendrecv, so no rank can block another (no deadlock). Checked against the
           exact sum, timed against the library's MPI_Allreduce for 8 B - 64 MiB, then fitted to Hockney's
           ring model t = 2(p-1) alpha + 2(p-1)/p * n / beta.
  deadlock every rank does a blocking Send to the right BEFORE its Recv from the left. Small messages fit in
           MPI's eager buffers and complete; above the eager limit Send waits for a matching Recv that no rank
           has posted yet -> deadlock. Run once per size under a timeout to find the protocol switch.

    mpirun -n 4 --oversubscribe python scripts/mpi_ring.py ring --out results/local_rtx3050ti/mpi_ring_p4.csv
    mpirun -n 2 python scripts/mpi_ring.py deadlock --bytes 65536      # exits 0 if it completed
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK, P = COMM.Get_rank(), COMM.Get_size()


def ring_allreduce(x: np.ndarray) -> np.ndarray:
    chunks = np.array_split(x.copy(), P)
    right, left = (RANK + 1) % P, (RANK - 1) % P
    buf = np.empty_like(chunks[0], shape=max(c.size for c in chunks))
    for step in range(P - 1):  # reduce-scatter: after P-1 steps rank r owns the full sum of chunk (r+1) % P
        send_i, recv_i = (RANK - step) % P, (RANK - step - 1) % P
        recv = buf[:chunks[recv_i].size]
        COMM.Sendrecv(chunks[send_i], dest=right, recvbuf=recv, source=left)
        chunks[recv_i] += recv
    for step in range(P - 1):  # all-gather: pass the finished chunks around the ring
        send_i, recv_i = (RANK + 1 - step) % P, (RANK - step) % P
        recv = buf[:chunks[recv_i].size]
        COMM.Sendrecv(chunks[send_i], dest=right, recvbuf=recv, source=left)
        chunks[recv_i][:] = recv
    return np.concatenate(chunks)


def timed(fn, reps):
    COMM.Barrier()
    ts = []
    for _ in range(reps):
        COMM.Barrier()
        t = MPI.Wtime()
        fn()
        ts.append(MPI.Wtime() - t)
    # Element-wise max across ranks with the buffer API (the pickle-based lowercase allreduce applies Python's
    # max to whole arrays and raises on ONE rank, which leaves the other blocked forever: no fault tolerance).
    local, worst = np.array(ts), np.empty(len(ts))
    COMM.Allreduce(local, worst, op=MPI.MAX)
    return float(np.median(worst))  # the slowest rank decides


def ring(out: str):
    rows = []
    for nbytes in [8 * 4 ** k for k in range(0, 13)]:  # 8 B .. 128 MiB
        if nbytes > 2 ** 26:
            break
        x = np.full(max(nbytes // 4, 1), RANK + 1, dtype=np.float32)
        expect = P * (P + 1) / 2
        got = ring_allreduce(x)
        ok = bool(COMM.allreduce(int(np.allclose(got, expect)), op=MPI.MIN))
        reps = 20 if nbytes < 2 ** 20 else 5
        t_ring = timed(lambda: ring_allreduce(x), reps)
        y = np.empty_like(x)
        t_lib = timed(lambda: COMM.Allreduce(x, y, op=MPI.SUM), reps)
        rows.append({"p": P, "bytes": x.nbytes, "correct": ok, "ring_s": t_ring, "mpi_allreduce_s": t_lib})
    if RANK == 0:
        n = np.array([r["bytes"] for r in rows], float)
        t = np.array([r["ring_s"] for r in rows])
        steps = 2 * (P - 1)
        A = np.stack([np.full_like(n, steps), steps / P * n], 1) / t[:, None]
        (alpha, inv_beta), *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
        fit = {"p": P, "alpha_s": float(alpha), "beta_Bps": float(1 / inv_beta), "transport": "shared memory (one host)",
               "mpi": MPI.Get_library_version().split(",")[0]}
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        Path(out).with_name(Path(out).stem + "_fit.json").write_text(json.dumps(fit, indent=2))
        for r in rows:
            print(f"{r['bytes']:>10} B  ring {1e6 * r['ring_s']:10.1f} us  MPI_Allreduce {1e6 * r['mpi_allreduce_s']:10.1f} us"
                  f"  correct={r['correct']}")
        print(json.dumps(fit))


def deadlock(nbytes: int):
    x = np.zeros(nbytes, dtype=np.uint8)
    y = np.empty_like(x)
    COMM.Send(x, dest=(RANK + 1) % P)      # every rank sends first...
    COMM.Recv(y, source=(RANK - 1) % P)    # ...and only then receives: fine if Send was buffered (eager)
    if RANK == 0:
        print(f"{nbytes} B: completed (eager)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["ring", "deadlock"])
    ap.add_argument("--out", default="results/local_rtx3050ti/mpi_ring.csv")
    ap.add_argument("--bytes", type=int, default=1024)
    a = ap.parse_args()
    ring(a.out) if a.action == "ring" else deadlock(a.bytes)
    sys.exit(0)
