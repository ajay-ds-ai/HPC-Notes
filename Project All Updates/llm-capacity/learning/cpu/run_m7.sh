#!/usr/bin/env bash
# M7: memory hierarchy. Two builds: scalar -O2 and AVX2 -O3 -march=native -ffast-math; pinned to one vCPU.
set -eu
cd "$(dirname "$0")"
OUT=../../results/learning/m7_memlat.csv
gcc -O2 -o memlat memlat.c
gcc -O3 -march=native -ffast-math -o memlat_vec memlat.c
{ echo "build,test,size_bytes,value"
  taskset -c 2 ./memlat | tail -n +2 | sed 's/^/O2,/'
  taskset -c 2 ./memlat_vec | tail -n +2 | grep -v chase | sed 's/^/O3native,/'; } > "$OUT"
echo "wrote $OUT"
