# High-Performance Computing (ME 766) — Weeks 3 & 4 Master Study Notes

---

## Administrative Announcements, Reference Material & Full-Stack Context

### Course & Schedule Updates
* **Upcoming Profiling Deep-Dive:** Dr. Mandar Gurav will lead the upcoming live sessions dedicated to practical profiling tools and bottleneck analysis.
* **Project Guidelines Status:** The official project expectations document and proposal Google Form are pending release by Professor Gopalakrishnan. Once released, TA sessions will be available for 1-on-1 scope validation.
* **How the Full AI-HPC Stack Connects (TA Session Synthesis):**
  * **Top-Down (AI/ML Engineers):** Write Python models in PyTorch, JAX, or vLLM.
  * **Middle Layer (Vendor Middleware & Libraries):** PyTorch does not talk to bare silicon; it calls pre-compiled vendor libraries—**cuBLAS** (GEMM), **cuDNN** (Convolutions/Attention), **CUTLASS**, **NCCL** (multi-GPU collectives), **NVSHMEM** (Partitioned Global Address Space / PGAS across GPUs), **NIXL** (KV-cache transfer across heterogeneous GPUs), and **GPUDirect Storage / GDS** (DMA straight from parallel storage NICs into GPU HBM bypassing the CPU).
  * **Bottom-Up (HPC Systems Architects):** Program the hardware directly via **OpenMP** (CPU shared memory), **CUDA / OpenACC / Triton** (GPU kernels), and **MPI** (multi-node message passing). Understanding the bottom layer allows you to diagnose why a ₹1 Crore/month cloud GPU cluster is running at 30% utilization and cut costs by 50%+.
  * **Checkpointing & Local Burst Buffers:** In 40,000-GPU training runs lasting months, hardware failures are guaranteed. Dumping checkpoints from all GPUs directly to central parallel storage stalls training. Instead, nodes write checkpoints rapidly to local NVMe **Burst Buffers**, allowing GPUs to immediately resume training while a background daemon trickles the checkpoint out to the shared parallel file system.

### Prescribed Reading & Reference Material (Weeks 3 & 4)
* **Primary Textbook:** Kirk & Hwu, *Programming Massively Parallel Processors (PMPP)*.
* **ATPESC 2025 Curriculum:** *Introduction to Parallel Programming with OpenMP*; *OpenMP (continued)*; *SYCL*; *Kokkos*; *Low Level GPU*; *Intro to Numerical Software*.
* **NVIDIA GPU Teaching Kit:** Modules 2–12 (CUDA C, parallelism, memory, patterns: Reduction [Mod 9], Scan [Mod 10], Stencil [Mod 8], Tiling [Mod 4]), Module 19 (Numba), Module 20 (OpenCL), Module 21 (OpenACC), Module 23 (Dynamic Parallelism), Module 24 (Multi-GPU), and Module 25 (CUDA Libraries).

---

## Topic 1: Shared-Memory Parallelism & OpenMP Fundamentals

### 1. Intuitive Core Concept (Layman Breakdown)
Every modern server node contains multiple CPU cores that share a single unified physical RAM address space. **OpenMP (Open Multi-Processing)** is an industry-standard, directive-based API (established in 1997) for C, C++, and Fortran that allows you to parallelize existing serial code incrementally by inserting compiler hints called **pragmas** (`#pragma omp ...`).

Instead of rewriting your entire program using low-level POSIX threads (`pthreads`), you write and validate your math serially first. Then, you annotate computationally heavy loops with OpenMP pragmas. If you compile *without* the OpenMP flag, the compiler simply treats the pragmas as inert comments and runs your clean serial code.

OpenMP operates on the **Fork-Join Execution Model**:
1. A program starts executing serially on a single **Master Thread (Thread 0)**.
2. When it hits a `#pragma omp parallel` directive, the master thread **forks** (spawns) a team of worker threads.
3. The team executes the parallel region concurrently across available CPU cores.
4. At the closing brace of the parallel block, all threads synchronize at an implicit barrier and **join** back together—only the master thread continues executing the subsequent serial code.

### 2. Visual Representation: The Fork-Join Execution Model
```text
        [ Master Thread (ID 0) ]
        (Serial Initialization)
                   │
                   ▼
     #pragma omp parallel (FORK)
     ┌─────────┬───┴─────┬─────────┐
     ▼         ▼         ▼         ▼
  [Thr 0]   [Thr 1]   [Thr 2]   [Thr 3]
  (Core 0)  (Core 1)  (Core 2)  (Core 3)
     │         │         │         │
     └─────────┴───┬─────┴─────────┘
      Implicit Barrier & JOIN
                   │
                   ▼
        [ Master Thread (ID 0) ]
           (Serial Cleanup)
```

### 3. The Systems & Enterprise Analogy
* **OpenMP Pragmas vs. Pthreads <-> JCL Batch Utility vs. Hand-Rolled Assembler Subtasks (`ATTACH`):** Writing raw `pthreads` is like writing z/OS Assembler code using `ATTACH`, `WAIT`, and `POST` macros to manage Task Control Blocks (TCBs) manually—powerful, verbose, and one pointer mistake crashes the region. OpenMP is like adding declarative control cards to a standard utility: you get 90% of the parallel performance with 10% of the code while keeping the business logic readable and portable.
* **Loop-Carried Dependency <-> Running Ledger Balance:** Calculating a customer's monthly interest independently across 10,000 accounts (`Interest[i] = Balance[i] * Rate`) has zero dependency across accounts and can be split across 16 engines (`parallel for`). Calculating a single account's running balance after each transaction (`Bal[i] = Bal[i-1] + Txn[i]`) requires Day $i-1$ to finish before Day $i$ can start—parallelizing it corrupts the ledger.

### 4. Deep-Dive Mechanics: Work-Sharing, Scheduling & Affinity

#### Work-Sharing Constructs
* **`#pragma omp parallel` vs. `#pragma omp parallel for`:**
  * `#pragma omp parallel` alone duplicates execution: *every* thread runs the *entire* block of code redundantly.
  * Adding `for` (`#pragma omp parallel for`) is a **work-sharing construct**: it partitions the $N$ loop iterations across the $P$ threads so each iteration runs only once.
* **When is a Loop Parallelizable?** Only when there are **no loop-carried dependencies**—each iteration writes to its own distinct memory location and never reads a value written by another iteration (e.g., `a[i] = a[i-1] + 1` is illegal to parallelize directly).
* **`collapse(2)` for Nested Loops:** If an outer loop has too few iterations to feed all cores (e.g., `M = 6` outer iterations on a 16-core CPU, while inner loop `N = 1000`), `#pragma omp parallel for collapse(2)` flattens the 2D loop nest into a single $M \times N = 6,000$ iteration space, balancing work evenly across all 16 threads.
* **Loop Scheduling Policies (`schedule(kind, chunk_size)`):**
  * **`static` (Default):** Divides $N$ iterations into equal contiguous blocks upfront at compile/launch time (e.g., 10,000 iterations on 4 threads -> 2,500 each). Lowest scheduling overhead; best for uniform work on homogeneous cores.
  * **`dynamic`:** Breaks the loop into small chunks (e.g., `schedule(dynamic, 16)` creates $10,000 / 16 = 625$ work units) placed in a shared queue. Threads grab the next chunk as soon as they finish. Higher atomic queue overhead, but essential when iterations have variable compute cost or when running on heterogeneous cores (e.g., Apple M-series with 4 Performance cores + 4 Efficiency cores, or when an OS background task hogs one core).
  * **`guided`:** Starts with large chunk sizes to minimize queue overhead and exponentially shrinks the chunk size toward the end of the loop to smooth out tail load imbalance.
* **Sections, Tasks & SIMD:**
  * **`#pragma omp sections`:** Functional parallelism—assigns distinct functions (`stageA()`, `stageB()`) to different threads.
  * **`#pragma omp task`:** Dynamic task generation for irregular, non-loop structures like trees, graphs, and linked lists.
  * **`#pragma omp simd`:** Instructs the compiler to vectorize the loop inside each core using wide SIMD registers (AVX-512 / ARM NEON), combining thread-level and data-level parallelism (`#pragma omp parallel for simd`).
* **`single` vs. `master`:**
  * **`#pragma omp single`:** Executed by *whichever single thread arrives first*; includes an **implicit barrier** at the end so all other threads wait before proceeding.
  * **`#pragma omp master`:** Executed strictly by **Thread 0 (Master)**; has **no implicit barrier** (other threads skip it and immediately continue executing subsequent code).
* **Thread Affinity & NUMA Pinning:** Left alone, the OS scheduler migrates threads across cores to balance background tasks, invalidating L1/L2 caches and triggering remote NUMA memory fetches. Setting `export OMP_PROC_BIND=close` and `export OMP_PLACES=cores` pins each thread to a dedicated physical core.

### 5. Practical Code Vignette (`hello_omp.c` & Compilation)
```c
#include <omp.h>
#include <stdio.h>

int main() {
    #pragma omp parallel
    {
        int id = omp_get_thread_num();    // Unique ID: 0 to (n-1)
        int n  = omp_get_num_threads();   // Total threads in team
        printf("Hello from thread %d of %d\n", id, n);
    } // Implicit barrier & Join here
    return 0;
}
```
```bash
# Compile with GCC/Clang enabling OpenMP and O3 auto-vectorization
gcc -fopenmp -O3 hello_omp.c -o hello_omp

# Set thread count & pin threads to physical cores in shell
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=close
export OMP_PLACES=cores
./hello_omp
```
* **Edge-Case Note:** Setting `OMP_NUM_THREADS=0` triggers a runtime warning (`value is too small`) and safely defaults to `1` thread (Thread 0 of 1). Threads always execute in non-deterministic order based on OS scheduling.

### 6. Pitfalls & Gotchas
* **Silent Loop Corruption:** OpenMP does *not* verify whether your loop is mathematically safe to parallelize; it will blindly parallelize a loop with carried dependencies and produce garbage outputs.
* **Oversubscription:** Setting `OMP_NUM_THREADS=64` on an 8-core machine does not run 64 threads in parallel—batches of 8 run while 56 wait, adding heavy context-switching overhead.
* **Forgetting `-O3`:** Compiling without `-O3` disables compiler loop unrolling and SIMD auto-vectorization, forfeiting a free 3x–4x speedup.

### 7. HPC Scorecard
* **Importance:** **9 / 10** — The foundational shared-memory paradigm; every CPU numerical library (OpenBLAS, MKL, PyTorch CPU backend) relies on OpenMP under the hood.
* **Difficulty:** **3 / 10** — Adding pragmas takes minutes; the challenge lies entirely in scoping variables and preventing race conditions.

---

## Topic 2: Data Scoping, Race Conditions, Synchronisation & Reductions

### 1. Intuitive Core Concept (Layman Breakdown)
Because OpenMP threads share the same global address space, any variable declared outside a parallel region is **shared by default**. 
* If multiple threads use a shared temporary scratch variable (`tmp`), they overwrite each other's intermediate math—the **#1 bug in OpenMP**.
* If multiple threads accumulate into a shared global counter (`sum += a[i]`), a **Read-Modify-Write Race Condition** occurs. Because `sum += a[i]` is three separate hardware steps (**1. Load `sum` from RAM -> 2. Add `a[i]` in ALU -> 3. Store `sum` back to RAM**), Thread 1 can read the old value of `sum` (`10`) before Thread 0 finishes writing its updated value (`15`), overwriting `15` with `12` and losing Thread 0's addition entirely.

### 2. Visual Representation: Race Condition vs. Parallel Tree Reduction
```text
❌ THE RACE CONDITION (Shared `sum = 10`)
   • Thread 0 reads sum (10), adds 5 -> 15
   • Thread 1 reads sum (10) BEFORE Thr 0 writes!
   • Thread 0 writes 15 to RAM
   • Thread 1 writes 10 + 2 = 12 to RAM
   • Result: 12 (Lost update! Expected 17)

✅ THE FIX: REDUCTION CLAUSE (`reduction(+:sum)`)
   [Thr 0: sum_0]   [Thr 1: sum_1]
         └───────┬───────┘
                 ▼
            [ Partial A ]      [ Partial B ]
                  └────────┬────────┘
                           ▼
                 [ Final Global Sum ]
   (Zero contention; combines in log2(P) steps)
```

### 3. The Systems & Enterprise Analogy
* **`shared` vs. `private` <-> CICS Common Work Area (CWA) vs. Transaction `WORKING-STORAGE`:** Declaring a variable `shared` is like placing it in CICS CWA—every concurrent task reads and overwrites the exact same bytes. Declaring it `private(tmp)` gives each task its own isolated copy in quasi-reentrant transaction working storage.
* **`critical` vs. `atomic` vs. `reduction` <-> Exclusive Table Lock vs. Hardware `CS` Instruction vs. End-of-Job Batch Merge:**
  * `critical` is like taking an exclusive table-level lock on every single row insert—safe, but turns a 16-engine parallel job into a single-file queue.
  * `atomic` is like a hardware Compare-and-Swap (`CS`) instruction on a single memory word—faster than a software mutex lock, but still serializes updates when all threads hit the same address.
  * `reduction` is like letting 16 batch partitions tally their own local subtotals in private registers and adding the 16 subtotals together once at the very end.

### 4. Deep-Dive Mechanics: Scoping & Synchronisation Hierarchy

#### Data Scoping Clauses
* **`shared(A)`:** One memory address accessed by all threads (default for variables declared outside the parallel block).
* **`private(tmp)`:** Creates a separate, **uninitialized** local copy of `tmp` for every thread; goes out of scope when the parallel block ends. (Declaring `int tmp` locally *inside* the loop body also makes it private, whereas `private(tmp)` is used when `tmp` was declared outside the loop).
* **`firstprivate(tmp)`:** Like `private`, but initializes each thread's private copy with the value `tmp` held right before entering the parallel region.
* **`lastprivate(tmp)`:** Copies the value from the thread that executes the **sequentially last iteration** ($i = N-1$) back out to the master variable after the loop finishes.
* **`threadprivate(var)`:** Makes a global/static variable persistently private to each thread across multiple consecutive parallel regions (ideal for per-thread Random Number Generator states or scratch buffers).

#### Synchronisation Construct Comparison Table

| Construct | Syntax | Mechanism & Scope | Cost | Best Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **Reduction** | `reduction(+:sum)` | Private partial per thread; combined in $\mathcal{O}(\log_2 P)$ tree at end. | **Lowest** | Accumulating sums, dot products, norms, `max`, `min`. |
| **Atomic** | `#pragma omp atomic` | Hardware-level atomic instruction on a **single** memory word update (`++`, `+=`). | **Low** | Uncontended single-variable updates, sparse bins. |
| **Critical** | `#pragma omp critical` | Software mutex lock around an arbitrary multi-statement code block. | **High** | Rare multi-statement updates, merging local histograms. |
| **Explicit Locks** | `omp_set_lock(&lk)` | Fine-grained programmatic lock variables (e.g., locking array element $i$). | **High** | Last resort when updating individual graph/tree nodes. |
| **Barrier** | `#pragma omp barrier` | Global stop sign: all threads wait until the slowest straggler arrives. | **Varies** | Separating dependent algorithm phases. |
| **Nowait** | `#pragma omp for nowait` | Removes the implicit barrier at the end of a `for` or `single` block. | **Saves Idle** | When the next loop has zero dependency on the current loop. |

### 5. Practical Code Vignette: Producer-Consumer Tasks & Reductions
```c
// 1. Idiomatic Parallel Sum via Reduction (Fast, Race-Free)
double sum = 0.0;
#pragma omp parallel for reduction(+:sum)
for (int i = 0; i < N; i++) {
    sum += a[i];
}

// 2. Producer-Consumer Pattern for Irregular Linked Lists / Graphs
#pragma omp parallel
{
    #pragma omp single // Only 1 thread traverses the list to generate tasks
    {
        for (Node* p = head; p != NULL; p = p->next) {
            #pragma omp task firstprivate(p) // Captures pointer p value safely
            process_node(p);                 // Any idle thread in the team executes this!
        }
        #pragma omp taskwait // Wait for all spawned child tasks to complete
    }
}
```

### 6. Pitfalls & Gotchas
* **Floating-Point Non-Associativity in Reductions:** Because $(a + b) + c \neq a + (b + c)$ in IEEE 754 floating-point math, running a parallel reduction on 4 threads vs. 8 threads changes the summation tree order and produces slight differences in the least-significant bits. When debugging parallel correctness against a serial baseline:
  * **Bitwise / tolerance match across varying thread counts (1, 2, 4, 8):** Healthy parallel code (minor $10^{-12}$ drift is normal FP rounding).
  * **Wildly changing answers on repeated runs with the same thread count:** You have an unprotected **data race**. Use ThreadSanitizer (`-fsanitize=thread`), Intel Inspector, or Linaro DDT to pinpoint the race.
* **Nested Parallelism Explosion:** Putting a `#pragma omp parallel` inside another `#pragma omp parallel` (disabled by default) causes 16 threads to each spawn 16 child threads = 256 threads, thrashing the CPU.

### 7. HPC Scorecard
* **Importance:** **10 / 10** — Race conditions and synchronization bottlenecks are the primary failure modes of shared-memory programming.
* **Difficulty:** **6 / 10** — Race conditions are silent bugs that pass casual compiler checks and only surface under load or via thread sanitizers.

---

## Topic 3: Parallelising Core ML Kernels, Cache Tiling & Parallel Patterns

### 1. Intuitive Core Concept (Layman Breakdown)
Every deep learning model—from ResNet to LLaMA—boils down to four fundamental computational kernel patterns:
1. **Elementwise (Map):** Activations (ReLU, GELU), scaling, vector addition (**SAXPY**) — *Low Arithmetic Intensity, Memory-Bound*.
2. **Reductions:** Loss calculation, LayerNorm/BatchNorm mean & variance, dot products, Softmax denominators — *Memory-Bound, requires tree reduction*.
3. **GEMM (General Matrix Multiply):** Linear layers, MLPs, Attention projections ($QK^T$), and Convolutions (via `im2col`) — *High Arithmetic Intensity, Compute-Bound (if tiled!)*.
4. **Stencils:** Convolutions, image blurring, PDE solvers — *Fixed neighborhood access with halo reuse*.

#### Why Naive GEMM Fails & How Cache Tiling Fixes It
In a naive 3-loop matrix multiplication ($C_{ij} = \sum_k A_{ik} B_{kj}$), the inner loop increments $k$:
* It reads row $i$ of $A$ contiguously (`A[i*K + k]`, **Stride-1** — good!).
* It reads column $j$ of $B$ vertically (`B[k*N + j]`, **Stride-$N$** — terrible!).

Because $B$ is accessed with Stride-$N$, every step jumps across an entire row in memory, causing a cache miss on almost every element and flushing lines from L1/L2 cache before they can be reused for the next row of $A$. Despite GEMM having a theoretical arithmetic intensity of $\mathcal{O}(N)$, naive GEMM runs at a tiny fraction of peak $\text{FLOP/s}$ because it is bottlenecked by DRAM reloads.

**Cache Tiling (Blocking)** solves this by partitioning the matrices into small $T \times T$ sub-blocks (e.g., $T = 32$ or $64$) that fit comfortably inside the CPU's fast **L1/L2 cache**. You load one $T \times T$ tile of $A$ and one $T \times T$ tile of $B$ into L1 cache once, perform all $T^3$ multiply-adds between them while they sit hot in L1, and only then move to the next tile.

### 2. Visual Representation: Naive Strided GEMM vs. Cache-Blocked Tiling
```text
❌ NAIVE GEMM (3 Loops: i, j, k)
   • Matrix A : Read row-wise (Stride-1: Fast)
   • Matrix B : Read col-wise (Stride-N: Slow!)
   • Penalty  : B misses L1 cache on every step;
                reloads from slow DRAM N times.

✅ CACHE-TILED GEMM (6 Loops: ii, jj, kk, i, k, j)
   • Step 1 : Load T x T tile of A into L1 Cache
   • Step 2 : Load T x T tile of B into L1 Cache
   • Step 3 : Do all T^3 multiply-adds while
              both tiles sit hot in L1 SRAM!
   • Step 4 : Advance to next tile.
```

### 3. Deep-Dive Mechanics: The Parallel Patterns of ML

#### 1. SAXPY & Dot Product
* **SAXPY ($y \leftarrow \alpha x + y$):** Combined thread + SIMD directive (`#pragma omp parallel for simd`). Arithmetic intensity is $\sim 1/6\text{ FLOP/byte}$ (FP32) or $\sim 1/12\text{ FLOP/byte}$ (FP64)—adding cores speeds it up only until the memory bus saturates.
* **Dot Product ($\sum x_i y_i$):** Maps pairwise multiplication and reduces via `#pragma omp parallel for reduction(+:dot)`.

#### 2. The Four Classic Parallel Patterns
* **Tree Reduction:** Combines $N$ elements in $\log_2 N$ parallel steps instead of $N$ serial steps (forms the basis of multi-GPU `All-Reduce`).
* **Scan (Prefix Sum):** Given input `[3, 1, 4, 2]`, computes running cumulative totals `[3, 4, 8, 10]`. Although it looks strictly sequential ($y_i = y_{i-1} + x_i$), work-efficient parallel tree algorithms compute it in $\mathcal{O}(\log_2 N)$ steps—used heavily in stream compaction, radix sort, and parallel sequence models.
* **Histogram (Privatization Pattern):** Counting data occurrences into $B$ bins (`hist[data[i]]++`) causes severe atomic contention if all threads hammer the same shared array. **Fix:** Each thread allocates a private `local[B]` array in L1 cache, tallies its slice with `#pragma omp for nowait`, and merges `local[B]` into `hist[B]` once at the end inside a `#pragma omp critical` block.
* **Stencil & `im2col` Convolution:** A 2D convolution is a learned stencil (each output pixel reads a $3 \times 3$ or $5 \times 5$ neighborhood). Rather than writing custom stencil loops for every filter size, frameworks use **`im2col` (Image-to-Column)**: unfolding overlapping image patches into columns of a large matrix so the entire convolution executes as a single highly-optimized **cuBLAS/BLAS GEMM** on Tensor Cores (trading extra memory footprint for massive speed).

#### 3. Softmax, LayerNorm & FlashAttention Fusion
* **Numerically Stable Softmax:** Requires three passes over a row vector $x$:
  $$\text{Pass 1 (Reduction): } m = \max_j x_j \quad \longrightarrow \quad \text{Pass 2 (Reduction): } \ell = \sum_j e^{x_j - m} \quad \longrightarrow \quad \text{Pass 3 (Elementwise): } y_i = \frac{e^{x_i - m}}{\ell}$$
  Unfused, this reads the vector from DRAM 3 times. Fusing all 3 passes into one cache-resident loop cuts memory traffic by 3x.
* **Attention ($\text{softmax}(\frac{QK^T}{\sqrt{d}})V$):** Combines two compute-bound GEMMs with a memory-bound Softmax in the middle. Naively materializing the $N \times N$ attention score matrix to HBM kills performance; **FlashAttention** tiles $Q, K, V$ into on-chip SRAM and fuses the online Softmax reduction so the $N \times N$ matrix never touches main memory.

#### 4. Data Layout: AoS vs. SoA & Sparsity
* **Array of Structs (AoS) vs. Struct of Arrays (SoA):**
  * **AoS (`struct { float x, y, z; } p[N];`):** Accessing `p[i].x` across a loop jumps by 12 bytes every step (strided, wastes 2/3 of every cache line and breaks SIMD coalescing).
  * **SoA (`float x[N], y[N], z[N];`):** All `x[i]` elements sit contiguously in memory (unit-stride, 100% cache line & SIMD/GPU warp coalescing).
* **Sparse Kernels (CSR / COO):** Used in graph neural networks, embeddings, and pruned models. Formats like **CSR (Compressed Sparse Row)** save memory and FLOPs, but indirect indexing (`A[col_idx[k]]`) ruins spatial locality and disables dense Tensor Core paths—only faster than dense GEMM when sparsity is very high (typically $>80\%\text{–}90\%$).

### 4. Practical Code Vignette: Naive vs. Cache-Tiled GEMM (`gemm.c`)
```c
// 1. NAIVE PARALLEL GEMM (Cache-unfriendly Stride-N on Matrix B)
#pragma omp parallel for collapse(2)
for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
        double s = 0.0;
        for (int k = 0; k < K; k++) {
            s += A[i * K + k] * B[k * N + j]; // B jumps by N every step!
        }
        C[i * N + j] = s;
    }
}

// 2. CACHE-TILED PARALLEL GEMM (6 Loops: Operates on T x T sub-blocks in L1/L2 Cache)
#pragma omp parallel for collapse(2)
for (int ii = 0; ii < M; ii += T) {
    for (int jj = 0; jj < N; jj += T) {
        for (int kk = 0; kk < K; kk += T) {
            for (int i = ii; i < ii + T; i++) {
                for (int k = kk; k < kk + T; k++) {
                    double a_ik = A[i * K + k];
                    #pragma omp simd
                    for (int j = jj; j < jj + T; j++) {
                        C[i * N + j] += a_ik * B[k * N + j]; // Unit-stride on C and B!
                    }
                }
            }
        }
    }
}
```
* **Multiplicative Speedup:** Tiling (cache reuse) and OpenMP threading (multi-core) are orthogonal optimizations—combining them multiplies their individual speedups.

### 5. HPC Scorecard
* **Importance:** **10 / 10** — Cache tiling, `im2col`, AoS-to-SoA conversion, and reduction fusion are the core mechanics behind every high-performance ML library.
* **Difficulty:** **7 / 10** — Tuning tile size $T$ to match L1/L2 cache capacity and handling non-divisible matrix boundary tails requires careful indexing.

---

## Topic 4: GPU Offload & Parallel Programming Models

### 1. Intuitive Core Concept (Layman Breakdown)
When moving compute from a multi-core CPU to a GPU accelerator, engineers choose from a spectrum of programming models trading **ease of porting/portability** against **low-level hardware control**:
1. **Directive-Based Offload (OpenMP `target`, OpenACC):** Annotate existing C/Fortran loops with pragmas; the compiler automatically generates GPU kernels and manages host-to-device memory transfers.
2. **Python JIT / Block-Level Kernels (Numba, OpenAI Triton):** Write GPU kernels in Python syntax. **Triton** operates at the *tile/block level* rather than the scalar thread level, automating shared-memory tiling and warp coalescing.
3. **Cross-Vendor C++ Abstractions (SYCL, Kokkos, OpenCL):** Write single-source C++ code that compiles across NVIDIA, AMD (ROCm), and Intel GPUs.
4. **Explicit Native Kernels (CUDA C++ / AMD HIP):** Full manual control over thread indices, shared memory banks, warp shuffles, and streams.

### 2. Visual Representation: The GPU Programming Model Spectrum
```text
[ HIGH ABSTRACTION / LOW BOILERPLATE ]
  1. Libraries (cuBLAS / cuDNN)
     • Zero kernel code; vendor-tuned assembly
          │
          ▼
  2. Directives (OpenMP `target` / OpenACC)
     • Pragma annotations on C/Fortran loops
          │
          ▼
  3. Block-Level Python (OpenAI Triton / Numba)
     • Python syntax; auto-coalescing & tiling
          │
          ▼
  4. Portable C++ (SYCL / Kokkos)
     • Single-source C++ across NVIDIA/AMD/Intel
          │
          ▼
  5. Native Kernels (Raw CUDA C++ / HIP)
     • Full thread/warp/shared-mem hardware control
[ MAXIMUM HARDWARE CONTROL ]
```

### 3. Deep-Dive Mechanics & Code Comparison Across Models

#### 1. OpenMP GPU Target Offload
Starting in OpenMP 4.0+, `#pragma omp target` offloads execution from the CPU host to the GPU device:
```c
#pragma omp target teams distribute parallel for \
    map(to: a[0:N], b[0:N]) map(from: c[0:N])
for (int i = 0; i < N; i++) {
    c[i] = a[i] + b[i];
}
```

#### 2. OpenACC Directive Offload
```c
#pragma acc parallel loop copyin(a[0:N], b[0:N]) copyout(c[0:N])
for (int i = 0; i < N; i++) {
    c[i] = a[i] + b[i];
}
```

#### 3. Explicit CUDA C++ Kernel
Every CUDA kernel maps a global 1D/2D/3D thread index to a data element and guards against out-of-bounds tail threads when $N$ is not a multiple of block size:
```cuda
__global__ void add_kernel(const float* a, const float* b, float* c, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; // Global flat thread index
    if (i < N) {                                   // Tail boundary guard!
        c[i] = a[i] + b[i];
    }
}

// Host Launch: Ceiling division (N + 255) / 256 ensures enough blocks to cover N elements
int threads_per_block = 256;
int blocks_per_grid   = (N + threads_per_block - 1) / threads_per_block;
add_kernel<<<blocks_per_grid, threads_per_block>>>(d_a, d_b, d_c, N);

cudaError_t err = cudaGetLastError();
cudaDeviceSynchronize(); // Surfaces async out-of-bounds kernel faults!
```

#### 4. Numba CUDA JIT (Python)
```python
from numba import cuda

@cuda.jit
def add_numba(a, b, c):
    i = cuda.grid(1)
    if i < a.size:
        c[i] = a[i] + b[i]
```

#### 5. Decision Matrix: Which Programming Model Should You Choose?

| Engineering Scenario | Recommended Tool / Model | Rationale |
| :--- | :--- | :--- |
| **Standard DL Layers (GEMM, Conv, Norm)** | **PyTorch + cuBLAS / cuDNN** | Vendor engineers spent years tuning assembly; hand-written kernels will lose. |
| **Custom Fused ML Op (e.g., Custom Attention/Loss)** | **OpenAI Triton** | Near-CUDA performance in Python; compiler handles shared-memory tiling and coalescing. |
| **Quick Custom Python Data Kernel** | **Numba (`@cuda.jit`)** | Zero C++ toolchain setup for Python data science pipelines. |
| **Porting Existing C / Fortran Codebase** | **OpenMP `target` / OpenACC** | Incremental pragma annotations; single codebase stays compilable on CPU. |
| **Cross-Vendor Supercomputer (AMD, Intel, NVIDIA)** | **SYCL / Kokkos** | Single-source modern C++ performance portability across Frontier (AMD) & Aurora (Intel). |
| **Maximum Hardware Control / Novel Architecture** | **CUDA C++ / CUTLASS** | Direct access to warp shuffles, Tensor Core MMA PTX instructions, and dynamic parallelism. |

### 4. Pitfalls & Gotchas
* **Unified Memory (`cudaMallocManaged`) Page Thrashing:** Unified memory provides a single pointer accessible from both CPU and GPU by migrating memory pages automatically on page faults. While convenient for prototyping, if both CPU and GPU touch the same array repeatedly, pages thrash back and forth over the slow PCIe bus. Use explicit `cudaMemcpyAsync` with pinned memory for production hot paths.
* **Silent Asynchronous CUDA Errors:** Because kernel launches return immediately to the CPU, an out-of-bounds memory access inside a CUDA kernel will not crash on the launch line—it surfaces later or silently produces zeros unless you call `cudaDeviceSynchronize()` and check `cudaGetLastError()`. Validate GPU kernels with `compute-sanitizer`.

### 5. HPC Scorecard
* **Importance:** **9 / 10** — Selecting the right abstraction layer prevents months of wasted engineering effort.
* **Difficulty:** **6 / 10** — Directive offload and Triton are approachable; raw CUDA C++ shared-memory synchronization (`__syncthreads()`) and bank-conflict avoidance require deep hardware mastery.

---

## Topic 5: Performance Optimisation in Practice

### 1. Intuitive Core Concept (Layman Breakdown)
Performance optimization is a strict empirical discipline, never a guessing game. You execute a five-step scientific loop:
1. **Measure a clean baseline** (with warmup, synchronization, and statistical averaging across runs).
2. **Locate the dominant bottleneck** using a profiler.
3. **Classify the bottleneck** on the Roofline (Memory-bound, Compute-bound, Sync-bound, or I/O-bound).
4. **Change exactly one thing** targeted at that specific limit.
5. **Re-measure and validate numerical correctness** (keep the change only if it measurably helps and passes accuracy tolerances).

### 2. Visual Representation: The Empirical Optimization Loop
```text
┌──────────────────────────────────────────┐
│ 1. MEASURE BASELINE                      │
│    Warmup, synchronize, average N runs   │
└────────────────────┬─────────────────────┘
                     ▼
┌──────────────────────────────────────────┐
│ 2. LOCATE HOTSPOT                        │
│    Use sampling profiler (perf / nsys)   │
└────────────────────┬─────────────────────┘
                     ▼
┌──────────────────────────────────────────┐
│ 3. CLASSIFY BOTTLENECK                   │
│    Check Roofline: Compute / Mem / I/O   │
└────────────────────┬─────────────────────┘
                     ▼
┌──────────────────────────────────────────┐
│ 4. CHANGE ONE THING                      │
│    Fuse, tile, pin threads, or use BF16  │
└────────────────────┬─────────────────────┘
                     ▼
┌──────────────────────────────────────────┐
│ 5. RE-MEASURE & VERIFY ACCURACY          │
│    Check tolerance vs serial; plot scale │
└──────────────────────────────────────────┘
```

### 3. Deep-Dive Mechanics: Compiler Vectorisation, Autotuning & Case Study

#### Helping the Compiler Auto-Vectorise Loops
Compilers want to emit AVX-512 / NEON SIMD instructions automatically, but they must act conservatively if they suspect **pointer aliasing** (two pointers `float *a` and `float *b` pointing to overlapping memory regions, which would create a loop-carried dependency).
* **Use the `restrict` keyword (`float * __restrict__ a`):** Promises the compiler that pointer `a` never overlaps with any other pointer, unlocking automatic SIMD vectorization.
* **Ensure Unit Stride & Data Alignment:** Allocate memory aligned to 64-byte cache line boundaries (`aligned_alloc(64, size)`) and keep inner loops Stride-1 without `if/else` branches.
* **Inspect Compiler Vectorization Reports:** Compile with `-fopt-info-vec` (GCC) or `-Rpass=loop-vectorize` (Clang) to see exactly which loops vectorized and why others failed.

#### Autotuning
Because cache sizes, register file sizes, and warp schedulers change across hardware generations (e.g., A100 vs. H100 vs. Apple M2), there is no single universal best tile size $T$ or CUDA block size (128 vs. 256 vs. 512). **Autotuning** runs an automated parameter sweep over tile dimensions, block sizes, and loop unroll factors on the target hardware to discover the empirical optimum (used internally by cuDNN, Triton, and `torch.compile` max-autotune).

#### Real-World Case Study: 4x Speedup on a Custom Attention-Bias Layer
* **Baseline Observation:** A custom attention-bias operation takes **$12\text{ ms}$ per call**; GPU utilization looks low and choppy.
* **Step 1 (Profile):** Nsight Systems reveals the layer launches **8 separate tiny elementwise kernels** (scale, add mask, add bias, dropout, etc.), all severely memory-bound and paying 8x HBM round-trip and kernel launch overheads.
* **Step 2 (Kernel Fusion):** Fuse the 8 elementwise operations into a **single kernel pass** so intermediate results stay in registers -> Runtime drops from **$12\text{ ms} \to 5\text{ ms}$** ($2.4\times$ speedup).
* **Step 3 (Precision Lever):** Switch inputs/outputs from FP32 to **BF16** (halving memory bandwidth traffic and enabling Tensor Cores) -> Runtime drops from **$5\text{ ms} \to 3\text{ ms}$**.
* **Step 4 (Verify):** Validate validation loss and accuracy against the FP32 baseline -> Unchanged. **Total verified speedup: $4.0\times$**.

### 4. Master Optimization Checklist (Before Stopping)
1. **Algorithm & Library Check:** Are you calling a vendor-tuned library (`cuBLAS`, `cuDNN`, `OpenBLAS`) instead of hand-rolling standard math?
2. **Precision Check:** Are you using `BF16`/`FP16` with `FP32` accumulation and tensor dimensions divisible by 8/16?
3. **Memory Layout Check:** Are data structures arranged in Struct-of-Arrays (SoA) with unit-stride (Stride-1) inner loops?
4. **Locality & Tiling Check:** Is hot data blocked/tiled to stay in CPU L1/L2 cache or GPU `__shared__` memory?
5. **Fusion Check:** Are chains of memory-bound elementwise and reduction ops fused (`torch.compile` / Triton)?
6. **Pipeline Overlap Check:** Is data loading prefetched by multi-process workers into pinned memory and overlapped with compute via asynchronous streams?
7. **Stopping Criterion:** Once your kernel approaches the Roofline ceiling (or Amdahl scaling roll-off), **stop optimizing**—a maintainable, correct code at 90% of peak beats fragile, unreadable code chasing the last 5%.

### 5. HPC Scorecard
* **Importance:** **10 / 10** — This structured optimization workflow is the exact rubric by which your final course project will be graded.
* **Difficulty:** **5 / 10** — The methodology is straightforward; the discipline lies in resisting premature optimization and changing only one variable per experiment.

---

## Pre-Lab / Homework Action Items (For Week 4/5)
1. **Parallelize Dot-Product & GEMM with OpenMP:** Compile `dot_reduction.c` and `gemm.c` on your Mac (using Homebrew `libomp` / GCC), sweep `OMP_NUM_THREADS=1, 2, 4, 8`, and plot the speedup roll-off curve (`scaling.sh`).
2. **Benchmark Naive vs. Tiled GEMM vs. BLAS:** Implement the 6-loop cache-tiled GEMM, measure achieved $\text{GFLOP/s}$, and compare it against naive GEMM and a native BLAS call (e.g., Apple Accelerate / OpenBLAS).
3. **GPU Offload Experiment:** Offload one kernel using OpenMP `target` or Python `Numba`/`Triton` and explicitly measure the Host-to-Device PCIe transfer time versus kernel compute time.
4. **One-Page Engineering Report:** Document the baseline bottleneck, the single targeted change applied, and the before/after measured results.