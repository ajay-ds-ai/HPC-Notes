// M9a: what the compiler vectorises (course W3-4 Topic 5; vectorisation notes). CSV on stdout.
// Build at -O2 (GCC 11: scalar) and -O3 -march=native (AVX2 + FMA); -fopt-info-vec shows which loops vectorised.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

__attribute__((noinline)) void saxpy(long n, float a, const float *x, float *y) { for (long i = 0; i < n; i++) y[i] = a * x[i] + y[i]; }
// c may alias a or b: the compiler must either not vectorise or add a runtime overlap check
__attribute__((noinline)) void add_alias(long n, float *a, float *b, float *c) { for (long i = 0; i < n; i++) c[i] = a[i] + b[i]; }
__attribute__((noinline)) void add_restrict(long n, float *restrict a, float *restrict b, float *restrict c) { for (long i = 0; i < n; i++) c[i] = a[i] + b[i]; }

typedef struct { float x, y, z, vx, vy, vz, m, q; } particle;  // AoS: 32 bytes per particle
__attribute__((noinline)) void move_aos(long n, particle *p, float dt) { for (long i = 0; i < n; i++) p[i].x += p[i].vx * dt; }
__attribute__((noinline)) void move_soa(long n, float *x, const float *vx, float dt) { for (long i = 0; i < n; i++) x[i] += vx[i] * dt; }

static void bench_saxpy(long n, const char *tag) {
    float *x = aligned_alloc(64, n * 4), *y = aligned_alloc(64, n * 4);
    for (long i = 0; i < n; i++) { x[i] = 1; y[i] = 2; }
    long reps = 2000000000L / n;
    double t = now();
    for (long r = 0; r < reps; r++) saxpy(n, 1.0001f, x, y);
    double dt = now() - t;
    printf("saxpy,%s,%ld,%.2f,GFLOPs\n", tag, n, 2.0 * n * reps / dt / 1e9);
    free(x); free(y);
}

int main(void) {
    printf("test,variant,n,value,unit\n");
    bench_saxpy(4096, "in L1");
    bench_saxpy(10000000, "from DRAM");
    long n = 4096, reps = 500000;
    float *a = aligned_alloc(64, n * 4), *b = aligned_alloc(64, n * 4), *c = aligned_alloc(64, n * 4);
    for (long i = 0; i < n; i++) { a[i] = 1; b[i] = 2; }
    double t = now(); for (long r = 0; r < reps; r++) add_alias(n, a, b, c);
    printf("aliasing,no restrict,%ld,%.2f,ns_per_elem\n", n, 1e9 * (now() - t) / (n * reps));
    t = now(); for (long r = 0; r < reps; r++) add_restrict(n, a, b, c);
    printf("aliasing,restrict,%ld,%.2f,ns_per_elem\n", n, 1e9 * (now() - t) / (n * reps));
    long np = 4000000;
    particle *p = aligned_alloc(64, np * sizeof(particle));
    float *x = aligned_alloc(64, np * 4), *vx = aligned_alloc(64, np * 4);
    for (long i = 0; i < np; i++) { p[i] = (particle){0, 0, 0, 1, 1, 1, 1, 1}; x[i] = 0; vx[i] = 1; }
    t = now(); for (int r = 0; r < 50; r++) move_aos(np, p, 0.01f);
    printf("layout,AoS,%ld,%.3f,ns_per_particle\n", np, 1e9 * (now() - t) / (np * 50.0));
    t = now(); for (int r = 0; r < 50; r++) move_soa(np, x, vx, 0.01f);
    printf("layout,SoA,%ld,%.3f,ns_per_particle\n", np, 1e9 * (now() - t) / (np * 50.0));
    return 0;
}
