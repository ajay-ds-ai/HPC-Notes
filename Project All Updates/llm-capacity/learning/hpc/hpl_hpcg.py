#!/usr/bin/env python3
"""N6: why HPL and HPCG rank the same machine so differently (course W1-2 benchmarks; W3-4 sparse formats).

  gemm   dense matrix multiply: the processor's practical compute ceiling, per precision
  hpl    HPL-like: dense LU factorisation + solve, 2/3 n^3 + 2 n^2 FLOPs (HPL proper runs fp64)
  hpcg   HPCG-like: the 27-point 3D stencil matrix A = 27 I - kron(T, T, T) (diagonal 26, neighbours -1) in CSR;
         one SpMV (2 FLOPs per nonzero) and 50 conjugate-gradient iterations (SpMV + 2 dots + 3 axpys each)
Bandwidth model for the SpMV: per nonzero 8 (value, fp64) or 4 (fp32) bytes + 4 (column index), plus the vectors:
roughly 0.17 FLOP/byte in fp64, so SpMV GFLOP/s ~= bandwidth x 0.17.

    python learning/hpc/hpl_hpcg.py --out results/learning/n6_hpl_hpcg.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp
import torch


def timed(fn, reps=3):
    fn()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def gpu_timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def stencil(n):
    t = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(n, n))
    return (27.0 * sp.identity(n ** 3) - sp.kron(t, sp.kron(t, t))).tocsr()


def cg_torch(A, b, iters):
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r @ r
    for _ in range(iters):
        ap = A @ p
        alpha = rr / (p @ ap)
        x += alpha * p
        r -= alpha * ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-dense", type=int, default=4096)
    ap.add_argument("--grid", type=int, default=64, help="stencil grid edge: grid^3 unknowns")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    nd, it = a.n_dense, 50

    # --- CPU (numpy / scipy on OpenBLAS, all cores), fp64 ---
    x = np.random.default_rng(0).random((nd, nd))
    rows.append({"proc": "CPU", "dtype": "fp64", "test": "gemm", "GFLOPs": 2 * nd ** 3 / timed(lambda: x @ x) / 1e9})
    rhs = np.ones(nd)
    rows.append({"proc": "CPU", "dtype": "fp64", "test": "hpl (LU solve)",
                 "GFLOPs": (2 / 3 * nd ** 3 + 2 * nd ** 2) / timed(lambda: sla.lu_solve(sla.lu_factor(x), rhs)) / 1e9})
    A = stencil(a.grid)
    nnz, n = A.nnz, A.shape[0]
    v = np.ones(n)
    t_spmv = timed(lambda: A @ v, reps=10)
    rows.append({"proc": "CPU", "dtype": "fp64", "test": "hpcg SpMV", "GFLOPs": 2 * nnz / t_spmv / 1e9,
                 "GBps_effective": (nnz * 12 + n * 24) / t_spmv / 1e9, "nnz": nnz})

    def cg_cpu():
        xk, rk = np.zeros(n), v.copy()
        pk, rr = rk.copy(), rk @ rk
        for _ in range(it):
            apk = A @ pk
            alpha = rr / (pk @ apk)
            xk += alpha * pk
            rk -= alpha * apk
            rr_new = rk @ rk
            pk = rk + (rr_new / rr) * pk
            rr = rr_new
    t_cg = timed(cg_cpu)
    rows.append({"proc": "CPU", "dtype": "fp64", "test": "hpcg CG (50 it)", "GFLOPs": it * (2 * nnz + 10 * n) / t_cg / 1e9})

    # --- GPU (torch), fp32 and fp64 ---
    for dt, name in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        g = torch.rand(nd, nd, device="cuda", dtype=dt)
        rows.append({"proc": "GPU", "dtype": name, "test": "gemm", "GFLOPs": 2 * nd ** 3 / gpu_timed(lambda: g @ g) / 1e9})
        bg = torch.ones(nd, 1, device="cuda", dtype=dt)
        rows.append({"proc": "GPU", "dtype": name, "test": "hpl (LU solve)",
                     "GFLOPs": (2 / 3 * nd ** 3 + 2 * nd ** 2) / gpu_timed(lambda: torch.linalg.solve(g, bg)) / 1e9})
        Ag = torch.sparse_csr_tensor(torch.from_numpy(A.indptr).long(), torch.from_numpy(A.indices).long(),
                                     torch.from_numpy(A.data), size=A.shape, dtype=dt, device="cuda")
        vg = torch.ones(n, device="cuda", dtype=dt)
        t_spmv = gpu_timed(lambda: Ag @ vg, reps=20)
        vb = 8 if dt == torch.float64 else 4
        rows.append({"proc": "GPU", "dtype": name, "test": "hpcg SpMV", "GFLOPs": 2 * nnz / t_spmv / 1e9,
                     "GBps_effective": (nnz * (vb + 8) + n * vb * 3) / t_spmv / 1e9, "nnz": nnz})
        rows.append({"proc": "GPU", "dtype": name, "test": "hpcg CG (50 it)",
                     "GFLOPs": it * (2 * nnz + 10 * n) / gpu_timed(lambda: cg_torch(Ag, vg, it), reps=3) / 1e9})
        del g, Ag
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    peak = df[df.test == "gemm"].set_index(["proc", "dtype"]).GFLOPs
    df["pct_of_gemm_ceiling"] = [100 * r.GFLOPs / peak[(r.proc, r.dtype)] for r in df.itertuples()]
    df["device"] = torch.cuda.get_device_name()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
