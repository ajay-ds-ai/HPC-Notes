# Independent CPU experiments (M7–M9)

Course topics the LLM-serving project did not exercise, measured on the laptop's WSL2 VM (2 Zen 3 cores × SMT;
L1d 32 KB, L2 512 KB, L3 16 MB; AVX2 + FMA). Expectations were written in `../../JOURNAL.md` before each run.

| Item | Source | Run | Output |
|---|---|---|---|
| M7 memory hierarchy (latency table, bandwidth per level, row vs column major) | `memlat.c` | `./run_m7.sh` | `results/learning/m7_memlat.csv` |
| M8 OpenMP (schedules, false sharing, reduction/atomic/critical, tasks, reproducibility) | `omp.c` | `gcc -O2 -fopenmp -o omp omp.c && ./omp` | `results/learning/m8_openmp.csv` |
| M9a vectorisation (saxpy, aliasing, AoS vs SoA) | `vec.c` | `gcc -O2 -o vec_O2 vec.c; gcc -O3 -march=native -fopt-info-vec-optimized -o vec_O3 vec.c` | `results/learning/m9_vec.csv` |
| M9b GEMM loop order and tiling vs MKL | `gemm.c` | `gcc -O3 -march=native -fopenmp -o gemm gemm.c && ./gemm <ijk|ikj|tiled> <n> <threads>` | `results/learning/m9_gemm.csv` |
| M9c cache simulation | `gemm.c` | `valgrind --tool=cachegrind --cache-sim=yes ./gemm <variant> 256 1` | `results/learning/m9_cachegrind.csv` |
| M9d gprof flat profile | `vec.c` | `gcc -O2 -pg -o vec_pg vec.c && ./vec_pg && gprof -b -p vec_pg gmon.out` | `results/learning/m9_gprof_flat.txt` |
