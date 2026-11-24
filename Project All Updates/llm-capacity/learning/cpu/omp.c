// M8: OpenMP mechanics measured (course W3-4). CSV on stdout: test,variant,threads,value,unit
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static double work(long i) { double x = 0; for (long k = 0; k < i; k++) x += 1e-9 * (double)k; return x; }

static void schedules(void) {
    const long N = 40000;  // iteration i costs ~i steps: a triangular, imbalanced loop
    const char *names[] = {"static", "static-1", "dynamic-16", "guided"};
    for (int t = 1; t <= 4; t *= 2)
        for (int s = 0; s < 4; s++) {
            omp_set_num_threads(t);
            double sink = 0, t0 = omp_get_wtime();
            if (s == 0) {
#pragma omp parallel for schedule(static) reduction(+:sink)
                for (long i = 0; i < N; i++) sink += work(i);
            } else if (s == 1) {
#pragma omp parallel for schedule(static, 1) reduction(+:sink)
                for (long i = 0; i < N; i++) sink += work(i);
            } else if (s == 2) {
#pragma omp parallel for schedule(dynamic, 16) reduction(+:sink)
                for (long i = 0; i < N; i++) sink += work(i);
            } else {
#pragma omp parallel for schedule(guided) reduction(+:sink)
                for (long i = 0; i < N; i++) sink += work(i);
            }
            printf("schedule,%s,%d,%.1f,ms\n", names[s], t, 1e3 * (omp_get_wtime() - t0));
            if (sink < 0) puts("");
        }
}

static void false_sharing(void) {
    const long iters = 200000000;
    for (int t = 2; t <= 4; t *= 2)
        for (int stride = 1; stride <= 8; stride *= 8) {  // 8 B apart (one cache line) vs 64 B apart (padded)
            volatile long *c = aligned_alloc(64, 64 * 8 * sizeof(long));
            for (int k = 0; k < 64 * 8; k++) c[k] = 0;
            omp_set_num_threads(t);
            double t0 = omp_get_wtime();
#pragma omp parallel
            { int id = omp_get_thread_num(); for (long i = 0; i < iters / t; i++) c[id * stride]++; }
            printf("false_sharing,%s,%d,%.1f,ms\n", stride == 1 ? "adjacent" : "padded", t, 1e3 * (omp_get_wtime() - t0));
            free((void *)c);
        }
}

static void sync_costs(void) {
    const long N = 20000000;
    omp_set_num_threads(4);
    double s = 0, t0 = omp_get_wtime();
#pragma omp parallel for reduction(+:s)
    for (long i = 0; i < N; i++) s += 1.0;
    printf("sum,reduction,4,%.2f,ns_per_add\n", 1e9 * (omp_get_wtime() - t0) / N);
    s = 0; t0 = omp_get_wtime();
#pragma omp parallel for
    for (long i = 0; i < N; i++) {
#pragma omp atomic
        s += 1.0;
    }
    printf("sum,atomic,4,%.2f,ns_per_add\n", 1e9 * (omp_get_wtime() - t0) / N);
    s = 0; t0 = omp_get_wtime();
#pragma omp parallel for
    for (long i = 0; i < N; i++) {
#pragma omp critical
        s += 1.0;
    }
    printf("sum,critical,4,%.2f,ns_per_add\n", 1e9 * (omp_get_wtime() - t0) / N);
}

static long fib_serial(int n) { return n < 2 ? n : fib_serial(n - 1) + fib_serial(n - 2); }
static long fib_task(int n, int cutoff) {
    if (n < 2) return n;
    if (n < cutoff) return fib_serial(n);
    long a, b;
#pragma omp task shared(a)
    a = fib_task(n - 1, cutoff);
    b = fib_task(n - 2, cutoff);
#pragma omp taskwait
    return a + b;
}

static void tasks(void) {
    const int n = 32;
    double t0 = omp_get_wtime();
    long r = fib_serial(n);
    printf("tasks,serial,1,%.1f,ms\n", 1e3 * (omp_get_wtime() - t0));
    for (int cutoff = 0; cutoff <= 20; cutoff += 20) {
        omp_set_num_threads(4);
        t0 = omp_get_wtime();
        long x = 0;
#pragma omp parallel
#pragma omp single
        x = fib_task(n, cutoff);
        printf("tasks,%s,4,%.1f,ms\n", cutoff ? "cutoff 20" : "no cutoff", 1e3 * (omp_get_wtime() - t0));
        if (x != r) printf("tasks,WRONG,0,0,x\n");
    }
}

static void reproducibility(void) {
    const long N = 10000000;
    for (int t = 1; t <= 4; t++) {
        omp_set_num_threads(t);
        double s = 0;
#pragma omp parallel for reduction(+:s) schedule(static)
        for (long i = 0; i < N; i++) s += (i % 2 ? -1.0 : 1.0) / (double)(i + 1);
        printf("reproducibility,sum,%d,%.17g,value\n", t, s);
    }
}

int main(void) {
    printf("test,variant,threads,value,unit\n");
    schedules();
    false_sharing();
    sync_costs();
    tasks();
    reproducibility();
    return 0;
}
