#!/usr/bin/env python3
"""G8: map each course concept (ME 766 lectures, Weeks 1-12) to where the project uses it and what it measured.

A curated table, not derived from raw data: every number in it is reported elsewhere from raw data
(the table or script named in the "Where" column).

    python scripts/course_map.py     # -> results/tables/t22_course_map.*
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_report_assets import write_table  # noqa: E402

ROWS = [
    # (lecture, concept, where in the project, evidence, report section)
    ("Weeks 1-2", "Roofline, arithmetic intensity, ridge point", "capbench/specs.py; t2",
     "T4 ridge 203 FLOP/B; decode at batch 1 is 1.1 FLOP/B, so memory-bound", "Pre-analysis"),
    ("Weeks 1-2", "Memory hierarchy and capacity sizing", "KV formula 2 L kv d b; t2",
     "28,672 B/token (1.5B): memory allows ~210 users, latency allows 3-7", "Pre-analysis"),
    ("Weeks 1-2", "Timing GPU code correctly (warm-up, sync, events)", "microbench.py, ceilings.py, loadgen warm-up",
     "CUDA events after warm-up; T4 repeat CV 1.9-3.4%", "Methodology"),
    ("Weeks 1-2", "SIMT execution, kernel-launch overhead", "graph_decoder.py; E2, E7",
     "Own CUDA graphs: 28.6 -> 20.8 ms/token; vLLM without graphs loses 31-50% throughput", "Launch-bound decode"),
    ("Weeks 1-2", "Memory coalescing, warps, data layout", "coalescing.py (Triton); M1",
     "Stride s reads 178/89/46/23 GB/s (32-byte sectors); paged KV needs ~1 KB contiguous per block", "Results"),
    ("Weeks 1-2, 12", "Kernel fusion (memory wall)", "kernels/fused_ops.py, fusion_bench.py; M2",
     "1,261 -> 893 kernels/step, graph step -7%; prefill RMSNorm 6.5x, SiLU-mul 1.64x = byte ratio", "Results"),
    ("Weeks 1-2", "Memory hierarchy latency table (CPU)", "learning/cpu/memlat.c; M7",
     "L1 0.9 / L2 3 / L3 10-13 / DRAM 107-180 ns; DRAM step at 8 MB = L2 TLB reach", "Results"),
    ("Weeks 3-4", "OpenMP scheduling, false sharing, synchronisation, tasks", "learning/cpu/omp.c; M8",
     "static 1.8x slower than guided; false sharing 42-121x; atomic 185x, critical 474x vs reduction", "Results"),
    ("Weeks 3-4, 5-7", "Vectorisation, loop order, tiling; cachegrind, gprof", "learning/cpu/vec.c, gemm.c; M9",
     "AVX2 4.1x in cache, 1.17x from DRAM; ijk->ikj 51x (L1 misses 49.7% -> 4.9%); tiling 1.9x at n = 2048", "Results"),
    ("Weeks 9-11", "Collective algorithms, non-blocking overlap", "scripts/mpi_collectives.py; M10",
     "Recursive doubling wins < 128 KB, Rabenseifner/ring at 32 MB; Iallreduce hides 31-57% with a free core, 0% without", "Results"),
    ("Week 12", "Statistical efficiency, critical batch size, 6ND", "learning/gpt/critical_batch.py; M11a",
     "B_crit = 81 sequences (10.4k tokens); MFU 4.7 -> 34.7% with batch", "Results"),
    ("Weeks 1-2 (FP notes)", "Mixed precision, loss scaling, master weights", "gpt/mixed_precision.py; N2",
     "45% of fp32 grads below fp16 min normal; pure fp16 loses 21.5% of updates at lr 3e-5; eps 1e-8 -> NaN", "Results"),
    ("Weeks 1-2, 3-4", "HPL vs HPCG; sparse formats (CSR)", "learning/hpc/hpl_hpcg.py; N6",
     "CPU: LU 61% vs CG 2% of peak; laptop GPU fp64 128 GFLOP/s < CPU, yet 5-6x CPU on CG (bandwidth)", "Results"),
    ("Weeks 1-2 (scheduling)", "Shortest-job-first vs FCFS (queueing)", "learning/queueing/sjf.py; L16, N9",
     "SJF mean latency -22..-47% (pred. -18..-45%); long-answer p95 3-10 s -> 11-52 s (starvation)", "Results"),
    ("Weeks 1-2", "Energy cost of data movement", "learning/energy/energy_per_op.py; N7",
     "4.2 pJ/FLOP vs 274 pJ/byte DRAM (66 L2): ~120x per fp16 operand; decode token energy = half weight streaming", "Results"),
    ("Weeks 3-4", "Fork-join, oversubscription, core affinity", "telemetry.CpuSampler; L14b, L14c",
     "Load generator < 20% of a core; engine thread spins at 92-98% of one core while waiting on the GPU", "Results"),
    ("Weeks 3-4", "Cache tiling and tile quantisation", "ceilings.py; t19",
     "4095/4097 GEMMs 8% slower than 4096/4160", "Results"),
    ("Weeks 5-7", "Sampling profiler (hotspots)", "py-spy on the vLLM engine",
     "73% of the engine loop in one penalty-path function", "Results"),
    ("Weeks 5-7", "Timeline profiling (Nsight / Kineto patterns)", "timeline_patterns.py; f17",
     "Eager: 1,260 launches/step, GPU 18% busy; graph replay: 29 launches, 89% busy", "Results"),
    ("Weeks 5-7", "Kernel-level breakdown", "profile_kernels.py; E12, H2",
     "Attention ~55% of prefill time at 1,500 tokens on the T4", "Pre-analysis"),
    ("Weeks 9-11", "Hockney alpha-beta, ring all-reduce", "allreduce_bench.py; X_allreduce",
     "Ring-model fit checked on synthetic data; measured on 2xT4 in session 4", "Scaling"),
    ("Weeks 9-11", "Network roofline for tensor parallelism", "specs.tp_predicted_speedup; E11",
     "Frozen TP prediction over PCIe: prefill 1.74-1.86x, decode 1.54-1.68x", "Scaling"),
    ("Weeks 9-11", "Data parallelism and load balancing", "servers/router.py (RR, JSQ, P2C); E11",
     "Two vLLM replicas behind our router (H11, H14)", "Approaches"),
    ("Week 12", "MFU and its decode analogue MBU", "utilisation.py; t21",
     "Serving MFU <= 8% (T4); chat decode MBU 44-60%", "Results"),
    ("Week 12", "Ceilings below the roof", "ceilings.py, roofline_ceilings.py; t19, f14",
     "Laptop GEMM 17.7 vs 15.2 TFLOP/s assumed; DRAM 183 of 192 GB/s", "Results"),
    ("Week 12", "Amdahl, Gustafson, strong and weak scaling", "capbench/scaling.py; E11",
     "Serial fraction and efficiency per load level for TP and DP", "Scaling"),
    ("Week 12", "Universal Scalability Law, Karp-Flatt", "usl.py, usl_analysis.py; t20, f15",
     "Prefix reuse: sigma 0.22 -> 0.07, N* 14 -> 67; no penalty: kappa / 3", "Results"),
    ("Weeks 1-2, 12", "Memory hierarchy: device vs host over PCIe", "offline_decode.py; WSL spill test",
     "Same kernel 1.96 ms in VRAM, 48 ms on spilled memory; batch 256 345 vs 37 ms/step", "Results"),
    ("Weeks 1-2, 12", "Queueing: Little's law, MVA, bounds", "capbench/mva.py; t12",
     "MVA within 9.7% (throughput) and 9.1% (latency) on the laptop", "Analytical models"),
    ("All", "Benchmark rigour: repeats, CIs, blind predictions", "stats.py, freeze_predictions.py; t17",
     "Blind predictions: 6-8% throughput error, 17-30% on p95 TTFT", "Results"),
]


def main():
    t = pd.DataFrame(ROWS, columns=["Lecture", "Concept", "Where in the project", "Evidence", "Report section"])
    print(t.to_markdown(index=False))
    write_table(t, "t22_course_map", "Course concepts and where this project uses them",
                colspec="p{1.4cm}p{3.4cm}p{3.6cm}p{5.6cm}p{2.0cm}")


if __name__ == "__main__":
    main()
