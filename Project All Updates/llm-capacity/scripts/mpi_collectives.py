#!/usr/bin/env python3
"""M10: MPI collective algorithms and communication/computation overlap (course W9-11).

  algos    MPI_Allreduce of 8 B .. 64 MiB (float32 sum), timed as the slowest rank's median. Run once per Open MPI
           algorithm, forced from the command line:
             mpirun -n 4 --oversubscribe --mca coll_tuned_use_dynamic_rules 1 --mca coll_tuned_allreduce_algorithm 3 \
                 python scripts/mpi_collectives.py algos --tag recursive_doubling --out <csv>
           (1 basic linear, 2 reduce + bcast, 3 recursive doubling, 4 ring, 5 segmented ring, 6 Rabenseifner)
  overlap  MPI_Iallreduce of 64 MiB started before ~50 ms of numpy matrix multiplies, waited for after. Three ways:
           blocking (communicate, then compute), non-blocking with no MPI call during the compute, and non-blocking
           with MPI_Test after every compute chunk (the library only advances a transfer inside MPI calls).
           overlap = (blocking - variant) / min(t_comm, t_compute): 1 = fully hidden, 0 = none.
           Run with one BLAS thread per rank (mpirun -x OMP_NUM_THREADS=1 -x OPENBLAS_NUM_THREADS=1): a first run let each
           rank's numpy start 4 BLAS threads, 16 threads on 4 vCPUs, and measured oversubscription instead.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK, P = COMM.Get_rank(), COMM.Get_size()


def slowest_median(fn, reps):
    COMM.Barrier()
    ts = []
    for _ in range(reps):
        COMM.Barrier()
        t = MPI.Wtime()
        fn()
        ts.append(MPI.Wtime() - t)
    worst = np.empty(reps)
    COMM.Allreduce(np.array(ts), worst, op=MPI.MAX)
    return float(np.median(worst))


def algos(tag, out):
    rows = []
    for nbytes in [8 * 4 ** k for k in range(13)]:
        if nbytes > 2 ** 26:
            break
        x = np.ones(max(nbytes // 4, 1), dtype=np.float32)
        y = np.empty_like(x)
        reps = 30 if nbytes < 2 ** 20 else 6
        t = slowest_median(lambda: COMM.Allreduce(x, y, op=MPI.SUM), reps)
        ok = bool(np.allclose(y, P))
        rows.append({"algorithm": tag, "p": P, "bytes": x.nbytes, "seconds": t, "correct": ok})
    if RANK == 0:
        new = not Path(out).exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{tag:20s} {r['bytes']:>10} B  {1e6 * r['seconds']:10.1f} us  correct={r['correct']}")


def overlap(out):
    n = 2 ** 24  # 64 MiB of float32
    x = np.ones(n, dtype=np.float32)
    y = np.empty_like(x)
    a = np.random.default_rng(RANK).random((384, 384))
    chunks = 40

    def compute():
        for _ in range(chunks):
            a @ a

    def compute_polling(req):
        for _ in range(chunks):
            a @ a
            req.Test()

    t_comm = slowest_median(lambda: COMM.Allreduce(x, y, op=MPI.SUM), 5)
    t_comp = slowest_median(compute, 5)
    t_block = slowest_median(lambda: (COMM.Allreduce(x, y, op=MPI.SUM), compute()), 5)

    def nonblocking():
        req = COMM.Iallreduce(x, y, op=MPI.SUM)
        compute()
        req.Wait()

    def nonblocking_poll():
        req = COMM.Iallreduce(x, y, op=MPI.SUM)
        compute_polling(req)
        req.Wait()

    t_nb = slowest_median(nonblocking, 5)
    t_poll = slowest_median(nonblocking_poll, 5)
    hide = min(t_comm, t_comp)
    rows = [{"p": P, "variant": v, "seconds": t,
             "overlap": (t_block - t) / hide if v.startswith("Iallreduce") else float("nan")}
            for v, t in (("communication alone", t_comm), ("compute alone", t_comp), ("blocking then compute", t_block),
                         ("Iallreduce, no MPI calls while computing", t_nb), ("Iallreduce, MPI_Test after each chunk", t_poll))]
    if RANK == 0:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{r['variant']:42s} {1e3 * r['seconds']:8.1f} ms  overlap {r['overlap']:5.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["algos", "overlap"])
    ap.add_argument("--tag", default="default")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    algos(a.tag, a.out) if a.action == "algos" else overlap(a.out)
    sys.exit(0)
