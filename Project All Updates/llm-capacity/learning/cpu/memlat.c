// M7: the memory hierarchy measured from user space (course W1-2, "latency table").
//   chase  : random cyclic pointer chase over N cache-line nodes; each load depends on the previous one, so the
//            time per step is the latency of the level the working set fits in.
//   stream : sequential read (sum) of a working set, repeated; single-thread bandwidth per level.
//   matrix : sum a 4096 x 4096 double matrix row-major vs column-major.
// Output: CSV lines on stdout. Build twice: -O2 (scalar) and -O3 -march=native -ffast-math (AVX2; reassociation lets
// the compiler vectorise the sums): the scalar stream loop is limited by its add chain (~43 GB/s), not by the cache.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct node { struct node *next; char pad[56]; } node;  // one 64-byte cache line per node

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static uint64_t rng = 88172645463325252ull;
static uint64_t xorshift(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static double chase(size_t bytes) {
    size_t n = bytes / sizeof(node);
    node *a = aligned_alloc(64, n * sizeof(node));
    size_t *perm = malloc(n * sizeof(size_t));
    for (size_t i = 0; i < n; i++) perm[i] = i;
    for (size_t i = n - 1; i > 0; i--) { size_t j = xorshift() % (i + 1); size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (size_t i = 0; i < n; i++) a[perm[i]].next = &a[perm[(i + 1) % n]];   // one random cycle through all nodes
    size_t steps = 20000000;
    node *p = &a[perm[0]];
    for (size_t i = 0; i < n; i++) p = p->next;                                // warm up: touch every node once
    double t = now();
    for (size_t i = 0; i < steps; i++) p = p->next;
    double dt = now() - t;
    if (p == NULL) puts("");                                                    // keep the chase alive
    free(a); free(perm);
    return dt / steps * 1e9;
}

static double stream(size_t bytes) {
    size_t n = bytes / sizeof(double);
    double *a = aligned_alloc(64, n * sizeof(double));
    for (size_t i = 0; i < n; i++) a[i] = 1.0;
    size_t reps = (size_t)(4e9 / bytes) + 1;                                    // ~4 GB read per size
    volatile double sink = 0;
    double t = now();
    // 16 independent accumulators: with AVX2 these become 4 vector registers, so the adds no longer wait on each
    // other and the loop can run at the cache's load rate (one accumulator is latency-bound at ~48 GB/s).
    for (size_t r = 0; r < reps; r++) { double acc[16] = {0};
        for (size_t i = 0; i < n; i += 16) for (int k = 0; k < 16; k++) acc[k] += a[i + k];
        for (int k = 0; k < 16; k++) sink += acc[k]; }
    double dt = now() - t;
    free(a);
    return reps * (double)bytes / dt / 1e9;
}

static void matrix(void) {
    const size_t n = 4096;
    double *m = malloc(n * n * sizeof(double));
    for (size_t i = 0; i < n * n; i++) m[i] = 1.0;
    // A local accumulator (a first version made it volatile, so every add went through memory and both orders
    // ran at the same slow pace: the instrument, not the cache, was measured).
    double s = 0, t = now();
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) s += m[i * n + j];
    double row = now() - t;
    t = now();
    for (size_t j = 0; j < n; j++) for (size_t i = 0; i < n; i++) s += m[i * n + j];
    double col = now() - t;
    if (s == 42) puts("");
    printf("matrix,row_major_ms,%.1f\nmatrix,col_major_ms,%.1f\nmatrix,ratio,%.1f\n", 1e3 * row, 1e3 * col, col / row);
    free(m);
}

int main(void) {
    printf("test,size_bytes,value\n");
    for (size_t kb = 4; kb <= 512 * 1024; kb *= 2) printf("chase_ns,%zu,%.2f\n", kb * 1024, chase(kb * 1024));
    for (size_t kb = 16; kb <= 256 * 1024; kb *= 4) printf("stream_GBps,%zu,%.1f\n", kb * 1024, stream(kb * 1024));
    matrix();
    return 0;
}
