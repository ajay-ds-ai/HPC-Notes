# High-Performance Computing (ME 766) — Weeks 5, 6 & 7 Master Study Notes

**Focus: Performance Profiling (CPU & GPU), Hardware Microarchitecture & LLM Inference Systems**

## Administrative Announcements, Reference Material & Books

### Course & Project Updates

- **Instructor & Schedule:** Dr. Mandar Gurav (Principal Engineer specializing in GPU & KV-Cache inference systems) led the Weeks 5–7 sessions while Professor Gopalakrishnan was traveling. Professor Gopalakrishnan will release the formal project evaluation rubric, mid-semester check-in details, and hardware access guidelines upon his return.
    
- **Project Expectations on Profiling:** A course project cannot simply report _"We parallelized the code and got a $4\times$ speedup on 16 cores"_. You must use profilers to scientifically justify **why** the speedup capped at $4\times$ instead of $12\times\text{–}16\times$ (e.g., proving whether the roll-off is caused by DRAM bandwidth saturation, Last-Level Cache misses, OpenMP spin-wait load imbalance, or PCIe transfer bottlenecks).
    

### Books, Communities, Tools & Papers Mentioned

- **Recommended Book (Python Optimization):** Micha Gorelick & Ian Ozsvald, _High Performance Python: Practical Performant Programming for Humans_ (2nd / 3rd Edition, O'Reilly) — The go-to reference for Cython, PyPy, NumPy vectorization, memory layouts, and profiling Python workloads.
    
- **Community & Benchmarking Platform:** **GPU MODE (`gpumode.com` / Discord)** — An active community hosting leaderboards and competitions for optimizing custom CUDA/Triton kernels across A100, H100, and B200 GPUs.
    
- **Architecture Whitepapers:** NVIDIA Architecture Whitepapers (**Volta V100**, **Ampere A100**, **Hopper H100**, **Blackwell B200 / RTX 5090**, **Grace Hopper GH200**, and **Vera Rubin**) — Essential reference tables for SM register counts, warp limits, and memory bus widths.
    
- **KV-Cache & Inference Ecosystem:**
    
    - **LMCache (`[github.com/LMCache/LMCache](https://github.com/LMCache/LMCache)`):** Apache-2.0 open-source distributed KV-cache layer that extends vLLM's KV store from GPU HBM out to CPU RAM, local NVMe disks, and remote storage (e.g., Redis, VAST Data).
        
    - **FlexKV (Tencent)**, **NVIDIA KV Block Manager**, **NVIDIA Dynamo**, and **NVIDIA NIXL** (Non-blocking Inference Xfer Library for heterogeneous GPU-to-GPU KV tensor transfers in disaggregated prefill/decode clusters).
        
    - **DeepSeek KV-Cache Compression (MLA):** Research trajectory reducing per-token KV-cache footprint from $\sim 389\text{ KB/token}$ (DeepSeek V1) $\to 48\text{ KB} \to 3.5\text{ KB} \to <1\text{ KB/token}$ ($\sim 890\text{ bytes}$).
        

## Topic 1: The Philosophy & Mechanics of Performance Profiling

### 1. Intuitive Core Concept (Layman Breakdown)

**"You cannot optimize what you cannot measure."** When you execute a binary, you only see the final output and total wall-clock time; without a profiler, you are completely blind to what the hardware actually did.

- **Path A (Guessing):** A developer assumes `Loop A` is slow, spends 2 days rewriting it, and gets a $+3\%$ overall speedup because the real bottleneck (`78%` of runtime spent in hidden string/memory allocations) was untouched.
    
- **Path B (Profiling):** Run the application under a profiler for 10 minutes, see that `78%` of time is spent in string allocations, replace temporary strings with `string_view`, re-profile, and achieve a **$10\times$ speedup** in under 1 hour.
    

Under the hood, profilers collect execution data using three distinct mechanisms:

1. **Sampling Profilers:** The OS fires a timer interrupt at fixed intervals (e.g., every $1\text{ ms}$) and records the current instruction pointer (PC) and call stack. If `matrix_mul()` appears in 600 out of 1,000 stack snapshots, the profiler estimates it consumes $\sim 60\%$ of runtime.
    
2. **Instrumentation Profilers:** The compiler or binary rewriter injects explicit `start_timer()` and `stop_timer()` probes at the entry and exit of every single function.
    
3. **Hardware Performance Counters (PMU):** Modern CPUs and GPUs contain a dedicated **Performance Monitoring Unit (PMU)**—special silicon registers (MSR registers) wired directly into the cores, caches, branch predictors, and memory controllers that silently count hardware events in real time with near-zero software overhead.
    

### 2. Visual Representation: The Three Profiling Mechanisms & Selection Matrix

```
1. SAMPLING (~1-5% Overhead)                 2. INSTRUMENTATION (2x-50x Overhead)
Timeline: ──▲────────▲────────▲────────►     void transform(Data* d) {
           t=10ms   t=20ms   t=30ms            start_timer("transform"); // <-- Injected Probe
          [main]   [main]   [main]             for (auto& x : d->items) x = op(x);
          [sort]   [matmul] [matmul]           stop_timer("transform");  // <-- Injected Probe
(Statistical approximation; misses tiny      } (Exact call counts & timings; massive overhead
 functions that finish between ticks)           if called 10 million times in a tight loop!)

2. HARDWARE PERFORMANCE COUNTERS / PMU (Near-Zero Overhead)
┌─────────────────────────────────────────────────────────┐
│ CPU / GPU Die                                           │
│  [Core ALUs] ──(Instructions Retired)──┐                │
│  [Branch Pred]─(Mispredictions)────────┼──► [ PMU MSR ] ──► Read by VTune / Nsight Compute / perf
│  [L1/L2/LLC] ──(Cache Hits / Misses)───┤    [Registers]     (Caution: Registers overflow if run
│  [DRAM Ctrl] ──(GB/s Bandwidth)────────┘                     for hours without flushing!)
└─────────────────────────────────────────────────────────┘
```

### 3. The Systems & Enterprise Analogy

- **Sampling vs. Instrumentation $\leftrightarrow$ Mainframe Strobe (Statistical Sampling) vs. CICS Trace / SMF Type 110 Accounting:**
    
    - **Sampling (`perf`, VTune Hotspots, Nsight Systems):** Works just like Compuware Strobe on z/OS—it wakes up every millisecond to peek at the Program Status Word (PSW) address. It adds $<2\%$ overhead and is safe for production, though a tiny subroutine that finishes between samples might be missed.
        
    - **Instrumentation (`gprof`, Valgrind/Callgrind):** Works like turning on full CICS auxiliary instruction tracing—every `CALL` and `RETURN` logs an event. You get exact call counts down to the last invocation, but running it on a tight inner loop slows the job down by $10\times\text{–}50\times$ and skews the timing of small routines.
        
    - **Hardware Counters (PMU):** Equivalent to IBM zSystems CPU Measurement Facility (CPU-MF) counters—hardware registers counting L1/L2/L3 cache misses and instruction cycles directly in silicon.
        

### 4. Deep-Dive Mechanics: Profiler Comparison & The 6-Step Workflow

|**Profiler Category**|**Mechanism**|**Runtime Overhead**|**Output Accuracy**|**Best Use Case**|**Example Tools**|
|---|---|---|---|---|---|
|**Sampling**|OS timer interrupt ($\sim 1\text{ ms}$) records call stack|**Very Low** ($1\%\text{–}5\%$)|Statistical approximation|**Step 1:** Initial hotspot discovery; production-safe|`perf`, VTune Hotspots, Nsight Systems|
|**Hardware Counters (PMU)**|Reads on-chip PMU MSR registers|**Near Zero** (unless replaying kernels)|Exact hardware event counts|**Step 2:** Deep dive into cache misses, SIMD, DRAM bandwidth|VTune Microarch, Nsight Compute, `perf stat`|
|**Instrumentation**|Compiler/binary injects entry/exit probes|**High** ($2\times\text{–}50\times$)|Exact call counts & call graph|**Step 3:** Targeted call-tree verification & memory bug hunting|`gprof` (`-pg`), Valgrind (`callgrind`, `memcheck`)|

#### Crucial Rules Before You Profile

1. **Always Compile with Both Optimization (`-O2` / `-O3`) AND Debug Symbols (`-g`):**
    
    - If you profile an unoptimized debug build (`-O0`), the compiler disables auto-vectorization and loop unrolling—you will waste days optimizing bottlenecks that the compiler would have eliminated automatically.
        
    - If you omit `-g`, the profiler only sees raw hexadecimal memory addresses (`0x401B3C`) instead of function names (`rhs_v_`) and source code line numbers.
        
    - _Note on Safe vs. Unsafe Compiler Flags:_ `-O2` and `-O3` are generally safe, whereas aggressive flags (like `-ffast-math`) can violate IEEE floating-point rules and alter numerical accuracy—always validate output against your baseline test suite.
        
2. **Lock Your Test Environment & Use Production-Representative Inputs:** Profiling results shift dramatically if you change the input size (e.g., $10^6$ vs. $10^9$ items shifts a code from L3-cache-resident to DRAM-bound), the compiler flags, or the target hardware (e.g., tuning for a laptop GPU or V100 does not guarantee optimal performance on an H100).
    
3. **When to Stop Optimizing (Stopping Criteria):**
    
    - **Hard SLA / Deadline Met:** E.g., a 24-hour weather forecast model must finish in $<2\text{ hours}$ (if it takes 5 days to predict tomorrow's weather, it is useless).
        
    - **Roofline Proximity:** Your kernel is already achieving $85\%\text{–}95\%$ of the machine's Peak Compute or Peak Memory Bandwidth roof.
        
    - **Economic ROI:** Spending $10,000 of engineering time to squeeze out a 5% speedup on a job that only costs $1,000 in cloud compute.
        

### 5. HPC Scorecard

- **Importance:** **10 / 10** — Choosing the wrong profiler type (e.g., running heavy instrumentation across 100 GPU kernels) either crashes your run or wastes days of engineering time.
    
- **Difficulty:** **3 / 10** — The taxonomy of Sampling vs. Instrumentation vs. PMU counters is clean and foundational.
    

## Topic 2: Classic CPU Profilers (`gprof`, `Valgrind/Callgrind` & `Memcheck`)

### 1. Intuitive Core Concept (Layman Breakdown)

Before reaching for vendor-specific suites, Linux provides two classic CPU analysis tools:

- **`gprof` (GNU Profiler):** Built directly into `gcc`/`gfortran`. By compiling with `-pg`, the compiler instruments every function to emit a `gmon.out` file upon completion, generating a **Flat Profile** (functions ranked in descending order of self execution time) and a **Call Graph**.
    
- **Valgrind (`Callgrind` & `Memcheck`):** A dynamic binary instrumentation framework that runs your existing compiled executable inside a synthetic CPU environment (**no recompilation required**).
    
    - **`Callgrind` + `KCachegrind`:** Counts every single machine instruction executed and renders visual, color-coded call-tree graphs.
        
    - **`Memcheck`:** Tracks every byte of memory allocated to catch memory leaks, out-of-bounds array reads/writes, uninitialized variables, and double-frees with exact file and line numbers.
        

### 2. Visual Representation: Reading a `gprof` Flat Profile & Call Graph

```
GPROF FLAT PROFILE (Real Ocean Model Simulation - Total Runtime: ~6,180 seconds):
% time   cumulative   self     calls     self s/call   total s/call   name
 43.18     2668.40   2668.40     111        24.04         24.04       rhs_v_        <-- #1 Target! (43% of total time)
 24.12     4159.00   1490.60     280         5.32          5.32       rhs_u_        <-- #2 Target! (24% of total time)
 12.45     4928.40    769.40     111         6.93          6.93       step_uv_      <-- #3 Target! (12% of total time)
 ...
  0.06     6175.20      3.80  10000000       0.00          0.00       tiny_helper_  <-- DANGER: 10M calls, 3.8s total!
  0.04     6177.56      2.36       1         2.36       6180.00       main          <-- Self time is only 2.36s!

KCACHEGRIND VISUAL CALL GRAPH:
[ main (100% total, 0.04% self) ]
       ├──► [ init_grid (0.1%) ]
       └──► [ timeloop (99.8% total, 1.6% self) ]
                  ├──► [ rhs_v_ (43.2%) ]  (Parallelize inside here: ~24s per call)
                  └──► [ caller_loop ] ──(10M calls)──► [ tiny_helper_ (0.06%) ]
                                                        (NEVER spawn OpenMP threads inside tiny_helper_!
                                                         Parallelize the outer loop in caller_loop instead!)
```

### 3. Deep-Dive Mechanics: Interpreting Profile Columns & Parallelization Strategy

#### Key Columns in `gprof` (From Live Ocean & Atmosphere Model Analysis)

1. **`% time`:** Percentage of the program's total runtime spent **strictly inside** this function itself (excluding time spent in child functions it calls).
    
2. **`self seconds`:** Total wall/CPU seconds spent directly inside this function across the entire run. The flat profile is sorted in descending order by this column.
    
    - _Why `main` appears near the bottom:_ Even though `main()` is the entry point of the entire 6,180-second run, `main` itself only spent $2.36\text{ seconds}$ doing setup/initialization before calling child subroutines—so its **self seconds** is $2.36\text{ s}$.
        
3. **`cumulative seconds`:** Running sum of `self seconds` from the top row down to the current row. It tells you when to stop reading the list: in the Ocean model, the top 4–8 functions account for $>95\%$ of the $6,180\text{ seconds}$ (whereas in some unlucky "flat/long-tail" applications, 50 functions each take $1\%\text{–}2\%$ of runtime).
    
4. **`calls` & The Fork-Join Overhead Trap:**
    
    - Look at `rhs_v_`: called `111` times, consuming `2,668 seconds` ($\sim 24\text{ seconds per call}$). Putting `#pragma omp parallel for` inside `rhs_v_` is a massive win—even $2$ cores saves $1,300+\text{ seconds}$, and a GPU shrinks $2,668\text{ s} \to \sim 30\text{ s}$.
        
    - Look at `tiny_helper_`: called **`10,000,000` times**, consuming only `3.8 seconds` total ($\sim 0.38\ \mu\text{s}$ per call). If you put `#pragma omp parallel for` _inside_ `tiny_helper_`, OpenMP will fork and join threads 10 million times—the thread launch overhead will make the program $100\times\text{–}1,000\times$ slower! Instead, look up the Call Graph to find the parent loop that calls `tiny_helper_` 10 million times, and parallelize that **outer caller loop**.
        
    - _Note on Inlined Functions:_ If the compiler inlines a small function (`inline`), its instructions are pasted directly into the caller—it disappears as a separate entry in binary profilers and its time is absorbed into the parent function.
        

#### `gprof` vs. `Valgrind` Comparison Table

|**Criterion**|**gprof**|**Valgrind (Callgrind / Memcheck)**|
|---|---|---|
|**Runtime Slowdown Overhead**|$2\times\text{–}5\times$|**$10\times\text{–}50\times$** (Run on small inputs!)|
|**Measurement Accuracy**|Hybrid (exact call counts + statistical time sampling)|**Exact instruction counts**|
|**Multithreading Support**|❌ **No** (Sees only main thread; skewed on OpenMP)|⚠️ Partial (Serializes thread execution)|
|**Memory Bug Detection**|❌ No|✅ **Yes (`Memcheck`)**|
|**Requires Recompilation?**|✅ Yes (`gcc -pg`)|❌ **No** (Works on any compiled binary with `-g`)|
|**GUI Visualizer**|❌ Plain text (`gprof2dot` external script needed)|✅ **`KCachegrind`** interactive GUI|

### 4. Practical Code Vignette: Commands for `gprof`, `Callgrind` & `Memcheck`

Bash

```
# 1. GPROF Workflow (Requires -pg compilation flag)
gcc -pg -g -O2 myapp.c -o myapp
./myapp                              # Automatically writes 'gmon.out' on exit
gprof myapp gmon.out > report.txt    # Generates Flat Profile + Call Graph text report

# 2. VALGRIND CALLGRIND Workflow (No -pg needed; visualizes in KCachegrind)
gcc -g -O2 myapp.c -o myapp
valgrind --tool=callgrind ./myapp    # Generates 'callgrind.out.<pid>'
callgrind_annotate callgrind.out.*   # Terminal annotation
kcachegrind callgrind.out.*          # Opens interactive visual call graph GUI

# 3. VALGRIND MEMCHECK Workflow (Finds out-of-bounds reads/writes & memory leaks)
valgrind --leak-check=full --track-origins=yes ./myapp
```

### 5. HPC Scorecard

- **Importance:** **8 / 10** — Essential for initial serial hotspot hunting and memory bug diagnosis before starting parallelization.
    
- **Difficulty:** **2 / 10** — Three-line CLI workflows available out-of-the-box on Linux.
    

## Topic 3: Advanced CPU & OpenMP Profiling with Intel VTune

### 1. Intuitive Core Concept (Layman Breakdown)

Traditional serial profilers (`gprof`, `Valgrind`) fail on parallel OpenMP/MPI code because they cannot see **thread contention**, **false sharing**, **barrier spin time**, or **NUMA cross-socket memory traffic**.

**Intel VTune Profiler** (freely downloadable as part of the Intel oneAPI HPC Toolkit) is the industry-standard CPU profiler for C, C++, Fortran, Python, and Java. It provides four powerhouse analysis modes demonstrated live in class:

1. **Hotspots Analysis:** Low-overhead sampling showing Bottom-Up and Top-Down call trees and source-line timings (User-Mode sampling works on both Intel and AMD CPUs; Hardware Event-Based sampling uses Intel PMU counters).
    
2. **HPC Performance Characterization & Microarchitecture Exploration:** Inspects **SIMD Vectorization %** (whether the compiler emitted `128-bit SSE`, `256-bit AVX2`, or `512-bit AVX-512` instructions) and execution stalls across heterogeneous **P-cores (Performance)** and **E-cores (Efficiency)**.
    
3. **Memory Access Analysis:** Tracks **DRAM Bandwidth utilization ($\text{GB/s}$)** histograms over time, **Last-Level Cache (LLC / L3) miss counts** caused by strided memory access, and **NUMA remote socket penalties**.
    
4. **Threading Analysis (OpenMP):** Displays a per-thread timeline showing **Effective Work (Brown)** vs. **Spin/Overhead Time (Red/Orange)** vs. **Sleep/Serial Gaps (White)**, along with a **Thread Concurrency Histogram**.
    

### 2. Visual Representation: VTune OpenMP Threading Timeline & Concurrency Histogram

```
VTUNE THREADING TIMELINE (OpenMP Load Imbalance vs. Dynamic Fix):
Master (T0): [Serial Init] ──► [████████████████████] ──► [Serial I/O] ──► [████████████████████]
Worker (T1):                   [██████████████░░░░░░]                      [███████████████████░]
Worker (T2):                   [█████████░░░░░░░░░░░]                      [███████████████████░]
Worker (T3):                   [████░░░░░░░░░░░░░░░░]                      [████████████████████]
                               ▲                    ▲                      ▲                    ▲
                       Static Schedule (Imbalanced: i^2 work)        Dynamic Schedule (Balanced!)
                       █ = Effective CPU Work (Brown)                ░ = Spin-Wait at Barrier (Red)

VTUNE THREAD CONCURRENCY HISTOGRAM (Target: Shift the tallest bar to the far right!):
Execution Time (s) ▲
               22s ┼                                      ███  <-- Good: 22s running on 32 threads
               16s ┼  ███ <-- BAD: 16s stuck on 1 thread  ███      (After full parallelization on 64
                      ███     (Serial Amdahl bottleneck!) ███       cores, 17s/28s sits at 64 threads!)
                   └───┴───────┴───────┴───────┴───────────┴──────► Active Thread Count
                       1       4       8      16          32
```

### 3. Deep-Dive Mechanics: Live Classroom Experiments & Hardware Insights

#### Experiment 1: Compiler Optimization Flags & SIMD Vectorization (`hotspots.c` — $1000 \times 1000$ MatMul)

In Session 13, Dr. Gurav compiled and profiled the exact same $1000 \times 1000$ matrix multiplication C code under four different compiler flags:

1. **`gcc -O0 -g` (Unoptimized):** Runtime = **$9.0\text{ seconds}$**. VTune HPC Characterization revealed **Vectorization = `0.2%`** (scalar execution, wasting 99.8% of SIMD lanes) and DRAM bandwidth utilization = `10%`.
    
2. **`gcc -O2 -g` / `-O3 -g` (Standard Optimization):** Runtime dropped to **$2.3\text{ seconds}$** ($4\times$ faster!). VTune showed **Vectorization = `100%`**, DRAM bandwidth utilization jumped to `75%` (peaking at $27\text{ GB/s}$ out of the laptop's $28\text{ GB/s}$ hardware maximum), _but_ VTune flagged that the compiler only emitted legacy **128-bit `SSE`** instructions (2 `double`s per instruction) because GCC defaults to generic x86 compatibility.
    
3. **`gcc -O3 -march=native -g` (Target-Specific Hardware Tuning):** Runtime dropped further from $0.61\text{ s} \to \mathbf{0.30\text{ seconds}}$ ($2\times$ faster than `-O3` alone, and **$30\times$ faster than `-O0`**!). Adding `-march=native` instructed GCC to inspect the host CPU and emit **256-bit `AVX2`** instructions (4 `double`s per cycle).
    
    - _Note on Manual Vectorization:_ When auto-vectorization fails on complex loops, engineers use **Intel Advisor** (now being integrated/deprecated into VTune), C++ SIMD libraries, compiler **Intrinsics** (`<immintrin.h>`), or inline Assembly.
        

#### Experiment 2: Diagnosing OpenMP Load Imbalance (`imbalance.c`) & The NUMA Trade-off

- **The Bug:** A loop `for (i = 0; i < N; i++) work(i);` where `work(i)` runs an inner loop proportional to `i` (so higher `i` takes much longer). Under default `schedule(static)` on 4 threads, Thread 0 gets the tiny iterations and finishes almost immediately, while Thread 3 gets the massive tail iterations.
    
- **VTune Diagnosis:** Total runtime was **$8\text{ seconds}$**. The VTune Threading timeline showed a staircase of red spin-wait bars, and the Concurrency Histogram showed all 4 cores active for only $1\text{ second}$.
    
- **The Fix:** Changing the pragma to `schedule(dynamic)` reduced runtime from **$8\text{ s} \to 5\text{ seconds}$**, and VTune's histogram shifted to 4 active cores for the majority of the run.
    
- **Why Not Use `schedule(dynamic)` Everywhere? (The NUMA First-Touch Trap):** On a dual-socket server (e.g., 2 CPUs, each with 8 DDR channels populated with 8 GB DIMMs = 64 GB per socket), Linux allocates physical RAM pages based on **First Touch**—whichever core first writes to `A[i]` places that memory page on its local socket's DRAM.
    
    - If you initialize and compute arrays using `schedule(static)`, Thread 0 on Socket 0 always processes `A[0...249999]` (100% local NUMA RAM access).
        
    - If you switch the compute loop to `schedule(dynamic)`, threads grab arbitrary chunks at runtime—Threads on Socket 1 constantly read pages stored on Socket 0 across the slow inter-socket interconnect (UPI / Infinity Fabric), saturating the cross-socket link and degrading performance at 32–64+ cores. **Rule:** Stick to `static` for uniform workloads; use `dynamic` only when load imbalance is proven by the profiler.
        

#### Experiment 3: Strided Memory Access & LLC Cache Misses (`strided_sum.c`)

- When summing an array with a large stride (`A[i * stride]`), VTune's **Memory Access** view pinpoints the exact C source line (`strided_sum.c:line_X`) and highlights a massive **Last-Level Cache (LLC / L3) Miss Count**. Because the CPU fetches a full **64-byte or 128-byte cache line** on every read and the code only uses 1 value before jumping 1,000 elements ahead, effective memory bandwidth collapses.
    
- **Multi-Core Memory Bandwidth Saturation Wall:** On a 64-core server with only $100\text{ GB/s}$ of DDR bandwidth, a memory-bound OpenMP code will scale up to $\sim 16\text{ cores}$, saturate the $100\text{ GB/s}$ bus, and completely flatline from 16 to 64 cores (which is why Intel introduced **Xeon CPU Max Series with on-package HBM** providing $\sim 1\text{ TB/s}$ of CPU memory bandwidth).
    

### 4. Practical Code Vignette: VTune CLI & Compiler Commands

Bash

```
# 1. Compile with O3, native AVX2/AVX-512 instructions, OpenMP, and debug symbols (-g)
gcc -O3 -march=native -fopenmp -g matmul.c -o matmul

# 2. Load Intel oneAPI VTune environment and launch GUI
source /opt/intel/oneapi/vtune/latest/env/vars.sh
vtune-gui &

# 3. Or run VTune from Command Line (e.g., Hotspots, Threading, or Memory Access)
OMP_NUM_THREADS=4 vtune -collect hotspots -result-dir r_hotspots ./matmul
OMP_NUM_THREADS=4 vtune -collect threading -result-dir r_threading ./imbalance
OMP_NUM_THREADS=4 vtune -collect memory-access -result-dir r_mem ./strided_sum
```

- _Remote / Air-Gapped Server Profiling Note:_ To profile multi-process applications inside Docker or on remote servers, install the target collector agent or run `vtune` with system-wide collection (`-target-system`) rather than attaching to a single PID.
    

### 5. HPC Scorecard

- **Importance:** **10 / 10** — VTune is the definitive microscope for CPU vectorization, OpenMP barrier spin time, and LLC cache misses.
    
- **Difficulty:** **6 / 10** — Hotspots and Threading views are intuitive; Microarchitecture Exploration requires familiarity with CPU pipelines and PMU metrics.


## Topic 4: GPU Profiling with NVIDIA Nsight Systems (`nsys`) & Nsight Compute (`ncu`)

### 1. Intuitive Core Concept (Layman Breakdown)

Traditional CPU profilers (`gprof`, Valgrind, standard Linux timers) are completely blind to what happens inside a GPU because GPUs execute thousands of threads asynchronously across separate hardware engines. When GPU code runs slowly, four unique hardware bottlenecks emerge that do not exist in serial CPU code:

Week 6_7-session_10_11_12_13 -Profilers.pdf+ 1

1. **Kernel Launch Overhead:** Launching thousands of tiny kernels where the 5–10 μs5\text{–}10\ \mu\text{s}5–10 μs launch cost exceeds the actual GPU execution time.
    
    week 2_hpc_fundamentals.pdf+ 1
    
2. **PCIe Data Transfer Bottlenecks:** Moving data back and forth between CPU Host RAM (`H2D`) and GPU Device VRAM (`D2H`) over a narrow PCIe bus.
    
    week7_session12_transcript.md+ 1
    
3. **Warp Divergence:** Threads within a 32-thread warp taking different `if/else` paths, serializing execution.
    
    Week 6_7-session_10_11_12_13 -Profilers.pdf
    
4. **Uncoalesced Memory Access:** Scattered memory reads/writes across a warp that waste HBM memory transactions.
    
    Week 6_7-session_10_11_12_13 -Profilers.pdf
    

To diagnose these without drowning in data, NVIDIA splits GPU profiling into a strict **Two-Profiler Strategy** (plus a third tool, _Nsight Graphics_, used exclusively for 3D rendering/gaming):

week7_session12_transcript.md+ 1

- **Step 1 — NVIDIA Nsight Systems (`nsys` — The Macro / Satellite View):** A low-overhead, system-wide sampling and trace profiler. It plots a unified chronological timeline of CPU threads, OS events, PCIe memory transfers (`H2D` / `D2H`), and GPU kernel executions. Use `nsys` **first** to see if your GPU is starving for data, stalling on CPU syncs, or spending 80% of its time in one specific kernel.
    
    Week 6_7-session_10_11_12_13 -Profilers.pdf+ 4
    
- **Step 2 — NVIDIA Nsight Compute (`ncu` — The Micro / Electron Microscope View):** A high-overhead, hardware-counter (PMU) profiler that inspects **one specific GPU kernel** in isolation. It replays that single kernel 20x–100x to capture every hardware register counter—plotting the kernel on the **Roofline Model**, measuring **Speed-of-Light (SOL %)** for compute vs. memory bandwidth, and auditing **Warp Occupancy**, **Register Pressure**, and **L1/L2 Cache Hit Rates**.
    
    week7_session12_transcript.md+ 4
    

### 2. Visual Representation: The Two-Profiler Workflow & Asynchronous Stream Overlap

```
                  STEP 1: NSIGHT SYSTEMS (`nsys` — System-Wide Timeline)
Time ────────────────────────────────────────────────────────────────────────────────►
NVTX Markers : [══════════ Train Step 2 ══════════][══════════ Train Step 3 ══════════]
CPU Thread   : [Launch]                            [Launch]
Copy (H2D)   : [Copy Chunk 0][Copy Chunk 1][Copy Chunk 2]   ◄── Copy Engine 1 (Host->Device)
GPU Compute  :               [Kernel: C0  ][Kernel: C1  ]   ◄── SM Compute Engines
Copy (D2H)   :                             [Copy Out: C0]   ◄── Copy Engine 2 (Device->Host)
                             ▲             ▲
                             └── OVERLAP! ─┘ (3 Hardware Engines working concurrently!)
                                    │
       Identify Dominant Kernel (e.g., `flux_v` or `gemm` taking 45% of GPU time)
                                    │
                                    ▼
                  STEP 2: NSIGHT COMPUTE (`ncu` — Single-Kernel Hardware Audit)
┌────────────────────────────────────────────────────────────────────────────────────┐
│ GPU Speed Of Light (SOL) Throughput:                                               │
│   Compute (SM) [██████████░░░░░░░░░░] 52.1%   Memory (DRAM) [███████████████████▉] 99.7% │
│   Verdict: Memory-Bandwidth Bound! (Pinned against the slanted Roofline ceiling)   │
└────────────────────────────────────────────────────────────────────────────────────┘
```

### 3. The Systems & Enterprise Analogy

- **Nsight Systems (`nsys`) ↔\leftrightarrow↔ Mainframe RMF (Resource Measurement Facility) / Sysplex Timeline Monitor:** RMF gives you the macro system view across LPARs, FICON channels, and CP utilization—showing you whether Batch Job X is waiting on DASD channel I/O (`H2D`/`D2H` transfer) or burning CP cycles.
    
    week7_session12_transcript.md+ 1
    
- **Nsight Compute (`ncu`) ↔\leftrightarrow↔ Mainframe Strobe / Instruction-Level Hardware Counter Trace on a Single CSECT:** Once RMF tells you that module `CALCINT` consumes 80% of CPU time, you attach a deep instruction profiler to `CALCINT` alone to inspect register pressure, pipeline stalls, and L1/L2 cache misses per line of source code.
    
    week7_session12_transcript.md+ 1
    
- **Driving Analogy (Cockpit Overload):** Driving with `nsys` is like looking at your car's standard dashboard (speedometer, RPM, fuel gauge). Opening `ncu` with `--set full` on every kernel is like stepping into a commercial airliner cockpit with 500 switches and gauges—if you don't enter with a specific hypothesis for a single kernel, you will be overwhelmed by metrics.
    
    week7_session12_transcript.md+ 1
    

### 4. Deep-Dive Mechanics: SM Hardware Limits, Occupancy & PCIe Topology

#### 1. Inside the Streaming Multiprocessor (SM) & The `2048` Thread Hardware Limit

Per NVIDIA's architecture whitepapers (Volta V100, Ampere A100, Hopper H100, and Blackwell), a GPU consists of dozens to over a hundred **Streaming Multiprocessors (SMs)**. Each SM is partitioned into **4 processing sub-blocks**, and each sub-block has its own dedicated **Warp Scheduler** and **Dispatch Unit**:

week7_session12_transcript.md+ 1

- **Diverse Execution Pipelines Inside Each SM:**
    
    - **FP32 Cores:** Standard 32-bit floating-point arithmetic.
        
        week7_session12_transcript.md
        
    - **INT32 Cores:** 32-bit integer arithmetic (can execute concurrently with FP32).
        
        week7_session12_transcript.md
        
    - **FP64 Cores:** Double-precision units for scientific computing.
        
        week7_session12_transcript.md
        
    - **Tensor Cores:** Specialized matrix-multiply-accumulate (MMA) engines for BF16/FP16/FP8/INT8.
        
        week5_ta_sesssion4.md+ 1
        
    - **SFUs (Special Function Units):** Dedicated hardware for expensive transcendental math (`sqrt`, `log`, `sin`, `cos`, `exp`).
        
        week7_session12_transcript.md
        
    - **LD/ST (Load/Store) Units:** Handle memory fetches and writes.
        
        week7_session12_transcript.md
        
- **The `2048` Resident Thread Limit & Register Pressure:**
    
    - Across V100, A100, and H100 architectures, the hardware maximum number of resident threads per SM is hardwired at **2048 threads2048\text{ threads}2048 threads (64 warps64\text{ warps}64 warps)**, with a register file of **65,53665,53665,536 (64K64\text{K}64K) 32-bit registers per SM**.
        
        week7_session12_transcript.md
        
    - **How Register Pressure Kills Occupancy:** Suppose you write a massive, 300-line monolithic GPU kernel that uses **200 registers per thread** to hold intermediate variables. Because the SM only has 65,53665,53665,536 registers total, the hardware can only fit:
        
        week7_session12_transcript.md
        
        Max Resident Threads=⌊65,536 registers200 registers/thread⌋≈327 threads (∼10 warps)\text{Max Resident Threads} = \left\lfloor \frac{65,536\text{ registers}}{200\text{ registers/thread}} \right\rfloor \approx 327\text{ threads } (\sim 10\text{ warps})Max Resident Threads=⌊200 registers/thread65,536 registers​⌋≈327 threads (∼10 warps)
        
    - **Achieved Occupancy:** 3272048≈15.9%\frac{327}{2048} \approx \mathbf{15.9\%}2048327​≈15.9%. When those 10 warps stall waiting 400 clock cycles for an HBM memory fetch, the Warp Scheduler has no other ready warps to swap in—leaving the SM's Tensor Cores, FP32 units, and SFUs sitting idle.
        
        week7_session12_transcript.md+ 1
        

#### 2. Overlapping Compute and Copy via CUDA Streams & Copy Engines

A modern GPU has independent **Compute Engines (SMs)** and **DMA Copy Engines** (one for Host-to-Device `H2D`, and a second for Device-to-Host `D2H`).

week7_session12_transcript.md

- **Serial Default Stream Trap:** If you transfer 10 GB of data (`300 ms`), run a kernel, and copy results back in a single default stream, `H2D`, `Compute`, and `D2H` execute strictly sequentially.
    
    week7_session12_transcript.md
    
- **Multi-Stream Pipelining:** By dividing the 10 GB array into 4 chunks and assigning each chunk to one of 4 independent **CUDA Streams** (`cudaStream_t`), all three hardware engines run simultaneously at steady state:
    
    week7_session12_transcript.md
    
    - _Copy Engine 1 (`H2D`):_ Transfers Chunk k+1k+1k+1 from CPU to GPU.
        
        week7_session12_transcript.md
        
    - _SM Compute Engine:_ Executes the kernel on Chunk kkk.
        
        week7_session12_transcript.md
        
    - _Copy Engine 2 (`D2H`):_ Transfers completed Chunk k−1k-1k−1 from GPU back to CPU.
        
        week7_session12_transcript.md
        

#### 3. NVTX (NVIDIA Tools Extension) Markers for PyTorch & vLLM

When profiling high-level frameworks like PyTorch or vLLM in `nsys`, a single training or inference step launches dozens of cryptic internal C++ kernels. **NVTX Markers** inject human-readable range labels (e.g., `train_step_2`, `prefill`, `decode`, `kv_cache_load`) onto the `nsys` timeline so you can visually bracket which group of 15 CUDA kernels belongs to a specific logical step.

week7_ta_session6.md+ 3

#### 4. Hardware Topology traps: PCIe Lanes, Switches & CPU Socket Affinity

Even before running `nsys`, hardware topology dictates your maximum achievable `H2D`/`D2H` bandwidth:

week7_session12_transcript.md

- **CPU PCIe Lane Starvation:** A consumer desktop CPU (e.g., AMD Ryzen 5 5600) only exposes **20 usable PCIe 4.0 lanes** physically on the chip. Even if a motherboard has four physical x16 PCIe slots, plugging in 4 GPUs (4×16=64 lanes4 \times 16 = 64\text{ lanes}4×16=64 lanes) forces all 4 GPUs through a shared **PCIe Switch**, slashing per-GPU transfer bandwidth when all GPUs communicate simultaneously. In contrast, workstation/server chips (e.g., AMD Threadripper PRO or EPYC / Intel Xeon) provide **128 to 148 PCIe 5.0 lanes**, giving all 8 GPUs dedicated, non-blocking x16 links directly to the CPU.
    
    week7_session12_transcript.md+ 2
    
- **Refurbished / Mismatched Hardware Trap:** A client bought a PCIe 5.0 GPU (internally wired as **x8 lanes**, such as an RTX 4060 Ti / 5060 Ti) and plugged it into an older **PCIe 3.0** refurbished server. Because the card only wired 8 lanes and fell back to PCIe 3.0 speeds (∼1 GB/s\sim 1\text{ GB/s}∼1 GB/s per lane), their maximum unidirectional `H2D` bandwidth collapsed from a expected 64 GB/s64\text{ GB/s}64 GB/s down to **8 GB/s8\text{ GB/s}8 GB/s**—crippling their entire pipeline.
    
    week7_session12_transcript.md+ 1
    
- **Dual-Socket NUMA Cross-Traffic:** On a dual-socket server (CPU 0 wired to GPUs 0–3; CPU 1 wired to GPUs 4–7), if a process running on CPU 0 controls GPU 5, every memory transfer must traverse the slow inter-socket CPU link (UPI / QPI / Infinity Fabric) before reaching the PCIe bus.
    
    week7_session12_transcript.md
    

#### 5. Nsight Compute (`ncu`) Key Metrics Diagnostic Table

|Nsight Compute Metric|Healthy Target|If Low →\to→ Root Cause & Investigation Path|
|---|---|---|
|**Compute Throughput (SOL %)**|**>70%> 70\%>70%**|Low arithmetic intensity; kernel is memory-bound or stalled on barriers/latencies.<br><br>Week 6_7-session_10_11_12_13 -Profilers.pdf+ 1|
|**Memory Throughput (SOL %)**|**>70%> 70\%>70%**|Uncoalesced (strided) memory access; L2 cache or DRAM bandwidth bottleneck.<br><br>Week 6_7-session_10_11_12_13 -Profilers.pdf+ 1|
|**Warp Occupancy %**|**>50%> 50\%>50%**|Excessive register usage per thread (`>64–128` regs) or excessive shared memory per block.<br><br>week7_session12_transcript.md+ 1|
|**Warp Execution Efficiency %**|**>80%> 80\%>80%**|Severe branch divergence (`if/else`) inside warps masking out active threads.<br><br>Week 6_7-session_10_11_12_13 -Profilers.pdf|
|**L2 Cache Hit Rate %**|**>80%> 80\%>80%**|Poor temporal/spatial cache reuse; working set exceeds L2 capacity (apply tiling!).<br><br>Week 6_7-session_10_11_12_13 -Profilers.pdf|
|**DRAM Bandwidth**|**Near Peak**|If DRAM bandwidth is near 100% while Compute SOL is low, the kernel is strictly memory-bound.<br><br>week6_session11_transcript.md+ 2|

> **Speed-of-Light (SOL) Golden Rule:** In `ncu`, at least one of **Compute SOL %** or **Memory SOL %** should be high (>70%–90%>70\%\text{–}90\%>70%–90%). If _both_ Compute SOL and Memory SOL are low (e.g., 15%15\%15% and 20%20\%20%), your kernel is suffering from severe latency stalls, poor occupancy, synchronization barriers, or tiny grid launch sizes.
> 
> Week 6_7-session_10_11_12_13 -Profilers.pdf+ 4

### 5. Practical CLI & Code Vignette (`nsys` & `ncu` Commands)

Bash

```
# 1. Nsight Systems (Macro Timeline Profile - Low Overhead, Run First!)
nsys profile --stats=true -o overlap_report ./overlap_app
nsys profile -o pytorch_train_report python3 train_nvtx.py
nsys-ui overlap_report.nsys-rep   # Open interactive timeline & stats view in GUI

# 2. Nsight Compute (Micro Kernel Profile - High 20x-100x Overhead, Target Specific Kernel!)
# ❌ BAD: Profiles ALL kernels with ALL metrics (takes hours on real apps and produces massive files)
ncu --set full -o bad_full_report ./overlap_app

# ✅ GOOD: Target ONLY the bottleneck kernel ('scale') and specific metric set ('roofline' or 'basic')
ncu --kernel-name scale --set roofline -o scale_roofline_report ./overlap_app
ncu-ui scale_roofline_report.ncu-rep
```

### 6. Pitfalls & Gotchas

- **Running `ncu --set full` Blindly:** Because `ncu` replays every kernel invocation dozens of times to read all PMU registers, running `--set full` without `--kernel-name` (and skip/capture counts) on a loop that calls a kernel 10,000 times will freeze your terminal for hours. Always filter by kernel name and launch count.
    
    week7_session12_transcript.md+ 2
    

### 7. HPC Scorecard

- **Importance:** **10 / 10** — `nsys` and `ncu` are the universal industry standard for all GPU performance engineering across PyTorch, vLLM, Triton, and CUDA.
    
    week7_ta_session6.md+ 2
    
- **Difficulty:** **7 / 10** — `nsys` timelines are intuitive to read within an hour; mastering `ncu`'s hundreds of microarchitectural warp stall counters takes dedicated practice.
    
    week7_session13_transcript.md+ 2
    

## Topic 5: Profiling Pitfalls, Compiler Vectorisation Flags & Project Lifecycle Strategy

### 1. Intuitive Core Concept (Layman Breakdown)

Even with world-class profilers installed, engineers routinely sabotage their own optimization efforts through six classic mistakes:

week7_session12_transcript.md+ 1

1. **Profiling an Unoptimized Debug Build (`-O0`):** Compiling with `-O0` disables compiler auto-vectorization (AVX/SSE) and register allocation. In Session 13's live `matmul` (1000×10001000 \times 10001000×1000) demo, `-O0` took **9.0 seconds9.0\text{ seconds}9.0 seconds** with **0.2%0.2\%0.2% vectorization**, whereas `-O2` / `-O3` took **2.3 seconds2.3\text{ seconds}2.3 seconds** with **100%100\%100% vectorization** (4×4\times4× faster without changing a single line of C code!). Furthermore, adding `-march=native` unlocked **256-bit AVX2** instructions instead of legacy 128-bit SSE2 instructions, dropping runtime further from **0.61 s→0.30 s0.61\text{ s} \to 0.30\text{ s}0.61 s→0.30 s**.
    
    week7_session13_transcript.md+ 3
    
2. **Ignoring Memory Bandwidth & Cache Misses:** Looking only at CPU time ("Hotspots") hides the fact that a loop is spending 80% of its cycles stalled on Last-Level Cache (LLC / L3) misses due to strided memory access.
    
    week7_session13_transcript.md+ 1
    
3. **Optimizing Non-Hotspots (Violating Amdahl's Law):** Spending days parallelizing a helper function that accounts for 1%1\%1% of total runtime (or a tiny function called 10 million times where OpenMP fork/join overhead destroys performance).
    
    week7_session12_transcript.md+ 2
    
4. **Not Re-Profiling After Every Fix:** Optimizing Function A (e.g., changing a data layout from AoS to SoA) can inadvertently alter cache behavior and slow down Function B.
    
    week7_session12_transcript.md+ 2
    
5. **Profiling with Toy / Tiny Inputs:** A 64×6464 \times 6464×64 test matrix fits entirely in L1 cache and hides all DRAM bandwidth bottlenecks; when deployed on a 16384×1638416384 \times 1638416384×16384 production matrix, the bottleneck shifts completely from compute to memory/I/O.
    
    week7_session12_transcript.md+ 2
    
6. **Using One Profiler for Everything:** No single tool covers the entire hardware/software stack.
    
    week7_session12_transcript.md+ 2
    

### 2. Visual Representation: Profiling Evolution Across a Project Lifecycle (Slide 34)

```
Profiling Analysis Complexity ▲
                              │                                       ╭───────────────────────────────╮
                         High │                                       │ 4. Deep Kernel Optimization   │
                              │                                       │  (Nsight Compute Roofline,    │
                              │                                       │   VTune Microarch & PMU)      │
                              │       ╭───────────────────────╮       ╰───────────────────────────────╯
                              │       │ 1. Serial Baseline    │                     ▲
                       Medium │       │  (gprof, Callgrind,   │       ╭─────────────────────────╮
                              │       │   VTune Hotspots)     │       │ 3. Intermediate Parallel│
                              │       ╰───────────┬───────────╯       │  (VTune Threading/Mem,  │
                              │                   ▼                   │   Nsight Systems Streams│
                          Low │       ╭───────────────────────╮       ╰─────────────────────────╯
                              │       │ 2. Initial Parallel   │                     ▲
                              │       │  (Basic Timers,       │─────────────────────┘
                              │       │   nsys / VTune Basic) │
                              └───────┴───────────────────────┴───────────────────────────────────────►
                                    Start                   Midpoint                        Completion
                                                         Project Progress
```

### 3. Deep-Dive Mechanics: Compiler Auto-Vectorisation & Stopping Criteria

#### 1. Compiler Flags & SIMD Vector Width (`-O0` vs. `-O2/-O3` vs. `-march=native`)

Modern x86 CPUs include wide vector registers: **SSE** (128-bit = 2 doubles / 4 floats), **AVX2** (256-bit = 4 doubles / 8 floats), and **AVX-512** (512-bit = 8 doubles / 16 floats).

week7_session13_transcript.md

- If you compile with `gcc -O3 prog.c` _without_ specifying the target architecture, GCC conservatively emits **128-bit SSE** instructions so the binary remains compatible with 15-year-old processors.
    
    week7_session13_transcript.md
    
- Passing **`-march=native`** (or `-xHost` on Intel compilers) instructs the compiler to query the local CPU die and emit full-width **256-bit AVX2** or **512-bit AVX-512** instructions, immediately doubling or quadrupling single-core SIMD throughput.
    
    week7_session13_transcript.md
    
- **Combined Single-Node Speedup Potential:** On an 8-core CPU with AVX-512 (8 FP64 lanes per core), combining multi-core OpenMP (`8x`) with SIMD vectorization (`8x`) yields up to a **64×64\times64× theoretical speedup** on a single node.
    
    week7_session13_transcript.md
    

#### 2. Dynamic vs. Static OpenMP Scheduling on Multi-Socket NUMA Nodes

In Session 13's VTune demo on `imbalance.c` (where loop iteration iii performs O(i)\mathcal{O}(i)O(i) work), switching `#pragma omp parallel for` from `schedule(static)` to `schedule(dynamic)` eliminated thread starvation and dropped runtime from **8.0 s→5.0 s8.0\text{ s} \to 5.0\text{ s}8.0 s→5.0 s**.

week7_session13_transcript.md

- **The NUMA Catch with `schedule(dynamic)`:** Why not make `dynamic` the universal default? On a multi-socket NUMA server, memory pages are physically placed on the RAM DIMMs wired to the socket of the thread that **first touches** (initializes) them. Under `schedule(static)`, Thread kkk always gets the exact same contiguous slice of array `A` across both the initialization loop and all subsequent compute loops—preserving 100% local NUMA memory access. Under `schedule(dynamic)`, threads grab arbitrary chunks at runtime, forcing CPU Socket 1 to constantly fetch array pages stored on CPU Socket 0's RAM across the slow inter-socket fabric. **Rule:** Use `static` by default for uniform workloads; use `dynamic` only when profiler timelines prove load imbalance.
    
    week7_session13_transcript.md+ 3
    

#### 3. Four Practical Criteria for When to Stop Optimizing

1. **Roofline Proximity:** Your kernel is already achieving 80%–95% of the hardware's Peak Compute or Peak Memory Bandwidth ceiling.
    
    Week 6_7-session_10_11_12_13 -Profilers.pdf+ 1
    
2. **SLA / Deadline Satisfaction:** Your weather simulation finishes in 2 hours for tomorrow's forecast, or your inference service meets its `P99 TTFT < 500 ms` SLO.
    
    week6_session11_transcript.md+ 1
    
3. **Engineering ROI vs. Cloud Spend:** Spending 3 weeks of engineering salary ($10,000) to squeeze out a 5% speedup on a job that only costs $1,000/year in cloud compute is a net loss (whereas a 5% speedup on a $1M/month cluster saves $600K/year).
    
    week2_ta_session.md+ 1
    
4. **Exhaustion of Algorithmic Levers:** Both compute and memory access patterns are coalesced, vectorized, and tiled, and further gains would require buying newer hardware.
    
    week6_session11_transcript.md+ 1
    

### 4. Summary Table of Common Profiling Mistakes & Fixes (Slide 33)

| Common Mistake                                 | Why It Sabotages Performance Engineering                                                                                                                                                   | Mandatory Best Practice                                                                                                 |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| **Profiling a `-O0` debug build**              | Disables SIMD auto-vectorization and loop unrolling; measures artificial compiler stalls.<br><br>week7_session13_transcript.md+ 1                                                          | Always compile with **`-O2 -g`** or **`-O3 -march=native -g`**.<br><br>week7_session13_transcript.md+ 2                 |
| **Ignoring memory bottlenecks**                | Hotspot timers show _where_ time goes, not _why_ (e.g., 61% LLC cache misses from Stride-NNN access).<br><br>week7_session13_transcript.md+ 1                                              | Pair hotspot profiling with **Memory Access / Cache Miss / Roofline** analysis.<br><br>week7_session13_transcript.md+ 2 |
| **Optimizing non-hotspots or tiny leaf calls** | Parallelizing a 1% function yields at most 1% gain; parallelizing a micro-function called 10710^7107 times adds massive thread fork/join overhead.<br><br>week6_session11_transcript.md+ 1 | Sort by **Self Seconds**; optimize only the top 2–5 hotspots; parallelize _above_ high-frequency loops                  |