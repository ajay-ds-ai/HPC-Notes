---
tags: [hpc, parallelism, architecture, gpu, fundamentals]
created: 2026-11-18
aliases: [ILP TLP SIMT SIMD, Flynn's Taxonomy, Types of Parallelism, SISD SIMD MISD MIMD]
---

# Parallelism: ILP, TLP, DLP, Flynn's Taxonomy, SIMT

## 1. Basics first

### Program, process, thread
- **Program:** code stored on disk (an executable).
- **Process:** a program that is running. It has its **own memory (address space)**, its own resources (files, etc.), and at least one thread. Processes are isolated from each other.
- **Thread:** the smallest unit of execution *inside* a process. Threads of the same process **share memory**, but each has its own program counter (PC), registers, and stack.

|               | Process                                  | Thread                                      |
| ------------- | ---------------------------------------- | ------------------------------------------- |
| Memory        | Own address space                        | Shared with sibling threads                 |
| Creation cost | Heavy                                    | Light                                       |
| Communication | IPC / message passing (MPI across nodes) | Shared memory (needs locks/synchronization) |
| Failure       | Isolated                                 | One bad thread can crash the whole process  |

> [!tip] Mainframe analogy
> A z/OS **address space** is like a process; **tasks (TCBs)** inside it are like threads.

### Core, clock, instruction
- **Core:** one hardware unit that executes a stream of instructions (one thread at a time, unless SMT).
- **Instruction:** one machine-level operation (load, add, multiply, branch...).
- **Clock cycle:** one tick of the processor clock. Performance = how much useful work gets done per cycle.

### Kernel (two different meanings!)
| | OS kernel | GPU/compute kernel |
|---|---|---|
| What | Core of the operating system (scheduling, memory, drivers) | A **function** that runs on the GPU, executed by thousands of threads |
| Example | Linux kernel, z/OS nucleus | A CUDA `__global__` function, e.g. matrix multiply |
| Launched by | Boots with the machine | Host CPU code ("launch a kernel with 1M threads") |

> [!warning] Don't mix them up
> In HPC/GPU talk, "kernel" almost always means the **GPU function**. In OS talk, it means the **operating system core**.

---

## 2. Three kinds of parallelism (what can run at the same time)

### ILP: Instruction-Level Parallelism
Parallelism **inside a single thread**: independent instructions overlap in time. The **hardware finds it automatically**; the programmer does not write anything special.

Techniques:
- **Pipelining:** split an instruction into stages (fetch, decode, execute, write back) so a new instruction starts every cycle, like an assembly line.
- **Superscalar:** several execution units, so 2-6+ instructions complete per cycle.
- **Out-of-order execution:** run later independent instructions while an earlier one waits (e.g. for memory).
- **Branch prediction / speculation:** guess which way an `if` goes and keep the pipeline full.

Example: `a = b + c;  d = e * f;` are independent, so both execute in the same cycle.
Limit: real code has dependencies and branches, so ILP typically saturates at about 4-8 instructions per cycle. CPUs invest heavily here; GPUs mostly do not.

### DLP: Data-Level Parallelism
The **same operation applied to many data items**. Examples: add two arrays, multiply matrices, apply a filter to every pixel. This is the heart of AI/ML and graphics. Implemented by **SIMD** and **SIMT** (below).

### TLP: Thread-Level Parallelism
Parallelism **across multiple threads/processes**, each with its own instruction stream. Implemented by:
- **Multicore CPUs:** each core runs a different thread.
- **SMT / Hyper-Threading:** one core interleaves 2+ threads to fill idle slots (e.g. while one waits on memory).
- **Multiple nodes:** processes on different machines (MPI), see [[Node vs GPU in HPC]].
- **GPUs:** thousands of threads in flight, used to **hide memory latency** (when one group stalls, another runs).

| | ILP | DLP | TLP |
|---|---|---|---|
| Unit | Instructions in one thread | Data elements | Threads / processes |
| Who exploits it | Hardware (automatic) | Compiler / programmer / hardware | Programmer (threads, MPI, CUDA) |
| Hardware | Pipeline, superscalar, OoO | SIMD units, GPU | Multicore, SMT, clusters |
| CPU vs GPU | CPU strong | Both (GPU strongest) | Both (GPU massive) |

---

## 3. Flynn's Taxonomy (classifying machines)

Classified by **number of instruction streams** and **data streams**.

|                          | Single Data | Multiple Data |
| ------------------------ | ----------- | ------------- |
| **Single Instruction**   | **SISD**    | **SIMD**      |
| **Multiple Instruction** | **MISD**    | **MIMD**      |

### SISD: Single Instruction, Single Data
- One instruction stream operating on one data item at a time. The classic sequential computer.
- Example: an old single-core CPU, or scalar code on one core.

### SIMD: Single Instruction, Multiple Data
- **One instruction operates on a vector of data** in lockstep.
- Example: `vaddps` adds 8 floats at once using AVX-256 (16 with AVX-512).
- Hardware: CPU vector units (SSE/AVX/NEON), IBM Z vector facility, GPU lanes, TPU systolic array (conceptually, see [[Systolic Array]]).
- Programmer view: explicit vector types/intrinsics, or the compiler **auto-vectorizes** loops.

```
SIMD:   [a0 a1 a2 a3] + [b0 b1 b2 b3]  ->  [c0 c1 c2 c3]   (one instruction)
```

### MISD: Multiple Instruction, Single Data
- Several different operations on the **same data stream**.
- Rare and mostly theoretical. Sometimes cited: fault-tolerant redundant systems (e.g. flight controllers run different code on the same input and vote), and pipeline-style streaming.

### MIMD: Multiple Instruction, Multiple Data
- Independent processors, each running **its own instructions on its own data**. This is what almost all modern parallel machines are.
- Examples: multicore CPU, an HPC cluster, a Parallel Sysplex.
- Two flavors:
  - **Shared memory:** all cores see one memory (threads, OpenMP).
  - **Distributed memory:** each node has its own memory and they exchange messages (MPI).

### Related programming/execution terms
- **SPMD (Single Program, Multiple Data):** the most common MIMD style. Every process/thread runs the **same program** but on different data, branching on its own ID/rank. Both MPI and CUDA are SPMD.
- **SIMT:** see below.

---

## 4. SIMT: Single Instruction, Multiple Threads (NVIDIA GPUs)

SIMT is a GPU execution model that **looks like MIMD to the programmer but runs like SIMD in hardware**.

- You write code **for one thread**, and launch thousands of them.
- Hardware groups threads into a **warp** (32 threads on NVIDIA; "wavefront" of 32 or 64 on AMD).
- All threads in a warp **execute the same instruction at the same time**, each on its own data, each with its own registers (and, since Volta, its own PC).
- A warp is one SIMD-like unit, but each thread is programmed as if independent.

### Warp divergence
If threads in a warp take different branches (`if/else`), the hardware runs **each path one after another**, masking off the inactive threads. Efficiency drops.

```
if (x > 0) A(); else B();
Warp of 32: 20 threads want A, 12 want B
-> Step 1: run A (12 idle)   Step 2: run B (20 idle)
```
Takeaway: keep threads in a warp on the **same path** and **access neighbouring memory** (coalescing).

### SIMD vs SIMT

| Aspect | SIMD (CPU vector) | SIMT (GPU) |
|---|---|---|
| Programmer writes | Vector operations explicitly (or relies on auto-vectorization) | Scalar code for one thread |
| Unit of work | A vector register (e.g. 8 lanes) | A warp (32 threads) |
| Branching | Needs masks written/generated by compiler | Handled by hardware (divergence), but costs performance |
| Registers/state | Lanes share one thread's state | Each thread has its own registers |
| Scale | 4-16 lanes per core | Tens of thousands of threads in flight |
| Ease of use | Harder to express | Easier to express, harder to make fast |

---

## 5. GPU thread hierarchy (CUDA)

```
Grid (the whole kernel launch)
 └─ Block (thread block, runs on one SM, can share fast memory + sync)
     └─ Warp (32 threads, executed in lockstep)
         └─ Thread (one lane of work, own registers)
```
- **SM (Streaming Multiprocessor):** the GPU's "core cluster"; runs several blocks, schedules warps.
- A **kernel launch** = "run this function on a grid of blocks of threads".
- Threads in the same block can cooperate through **shared memory**; blocks cannot (they run independently, in any order).

---

## 6. Putting it together: parallelism at every level

| Level | Parallelism type | Flynn class | Tool |
|---|---|---|---|
| Inside one CPU core | ILP | SISD (superscalar) | Hardware (automatic) |
| CPU vector unit | DLP | SIMD | AVX, compiler auto-vectorization |
| Cores of a CPU | TLP | MIMD (shared memory) | Threads, OpenMP |
| GPU warp | DLP + TLP | SIMT (SIMD-like) | CUDA, kernels |
| Many GPUs / nodes | TLP | MIMD (distributed memory) | MPI, NCCL, see [[Node vs GPU in HPC]] |

> [!note] Key idea
> **ILP** = overlap instructions in one thread (hardware does it). **DLP** = same operation on lots of data (SIMD/SIMT). **TLP** = many threads/processes at once (MIMD). CPUs lean on ILP + a few strong threads; GPUs lean on DLP + massive TLP.

> [!tip] Rule of thumb
> CPU = few powerful cores, low latency per thread. GPU = thousands of simple threads, high throughput. ML workloads are huge DLP, so they suit GPUs and [[GPU vs TPU|TPUs]].

## Quick glossary
- **Latency:** time for one task. **Throughput:** tasks completed per unit time.
- **Lane:** one element slot of a SIMD vector.
- **Coalescing:** neighbouring threads reading neighbouring memory addresses in one transaction.
- **Occupancy:** how many warps are resident on an SM relative to its maximum.
- **Amdahl's law:** the serial fraction of a program limits total speedup.

Related: [[Node vs GPU in HPC]] · [[GPU vs TPU]] · [[Systolic Array]] · [[LLM GPU Memory Requirements]] · [[CUDA]] · [[MPI]] · [[Amdahl's Law]]