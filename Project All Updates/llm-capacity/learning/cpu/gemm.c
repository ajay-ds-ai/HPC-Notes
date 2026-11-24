// M9b: GEMM loop order and cache blocking (course W3-4 Topic 3, gemm.c vignette).
//   ./gemm <ijk|ikj|tiled> <n> [threads]   prints: variant,n,threads,seconds,GFLOPs
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BS 64

__attribute__((noinline)) void gemm_ijk(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) { float s = 0; for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j]; C[i * n + j] = s; }
}
__attribute__((noinline)) void gemm_ikj(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) { float a = A[i * n + k]; for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j]; }
}
__attribute__((noinline)) void gemm_tiled(int n, const float *A, const float *B, float *C) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += BS)
        for (int jj = 0; jj < n; jj += BS)
            for (int kk = 0; kk < n; kk += BS)
                for (int i = ii; i < ii + BS; i++)
                    for (int k = kk; k < kk + BS; k++) {
                        float a = A[i * n + k];
                        for (int j = jj; j < jj + BS; j++) C[i * n + j] += a * B[k * n + j];
                    }
}

int main(int argc, char **argv) {
    const char *v = argc > 1 ? argv[1] : "tiled";
    int n = argc > 2 ? atoi(argv[2]) : 1024, t = argc > 3 ? atoi(argv[3]) : 1;
    omp_set_num_threads(t);
    float *A = aligned_alloc(64, (size_t)n * n * 4), *B = aligned_alloc(64, (size_t)n * n * 4), *C = aligned_alloc(64, (size_t)n * n * 4);
    for (long i = 0; i < (long)n * n; i++) { A[i] = 1.0f / (1 + i % 7); B[i] = 1.0f / (1 + i % 5); C[i] = 0; }
    double t0 = omp_get_wtime();
    if (!strcmp(v, "ijk")) gemm_ijk(n, A, B, C); else if (!strcmp(v, "ikj")) gemm_ikj(n, A, B, C); else gemm_tiled(n, A, B, C);
    double dt = omp_get_wtime() - t0;
    printf("%s,%d,%d,%.4f,%.2f\n", v, n, t, dt, 2.0 * n * n * n / dt / 1e9);
    return C[n] < 0;
}
