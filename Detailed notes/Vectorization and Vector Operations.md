---
tags: [hpc, simd, vectorization, performance, fundamentals]
created: 2026-11-18
aliases: [Vectorisation, Vector Operations, SIMD Vectorization, Auto-vectorization]
---

# Vectorization and Vector Operations

## In brief
A **vector operation** applies **one instruction to many data elements at once**. **Vectorization** means rewriting or compiling code so that it uses such operations instead of processing one element at a time (scalar).

This is the practical, programmer-facing side of **SIMD** (see [[Parallelism - ILP TLP DLP and Flynn's Taxonomy]]).

> [!warning] Two meanings of "vector"
> - **Hardware/HPC sense (this note):** a small fixed-size group of values processed by one instruction (e.g. 8 floats).
> - **Math/ML sense:** a 1-D array of numbers (embeddings, etc.). Related, but not the same thing.

---

## 1. Scalar vs vector

```
Scalar (SISD):  4 instructions        Vector (SIMD):  1 instruction
 c0 = a0 + b0                          [c0 c1 c2 c3] = [a0 a1 a2 a3] + [b0 b1 b2 b3]
 c1 = a1 + b1
 c2 = a2 + b2
 c3 = a3 + b3
```

| Term | Meaning |
|---|---|
| **Vector register** | A wide register holding several values (e.g. 256 bits = 8 x 32-bit floats) |
| **Lane** | One element slot inside the vector register |
| **Vector width** | Total register size: SSE 128-bit, AVX2 256-bit, AVX-512 512-bit, ARM NEON 128-bit |
| **Vector length (VL)** | Number of elements per operation = width / element size |

Example: AVX2 (256-bit) holds **8 x FP32** or **4 x FP64** or **16 x FP16**. Smaller data types give more lanes, which is one reason low precision (BF16, INT8) is so fast for ML.

**Ideal speedup is roughly the number of lanes** (8x for 8 floats), but real gains are lower because of memory limits and overhead.

---

## 2. Example

Scalar loop:
```c
for (int i = 0; i < n; i++)
    c[i] = a[i] + b[i];
```

Hand-vectorized with AVX2 intrinsics (8 floats per iteration):
```c
for (int i = 0; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);   // load 8 floats
    __m256 vb = _mm256_loadu_ps(&b[i]);
    __m256 vc = _mm256_add_ps(va, vb);    // 1 instruction, 8 adds
    _mm256_storeu_ps(&c[i], vc);          // store 8 floats
}
// plus a scalar "remainder" loop for the last n % 8 elements
```

---

## 3. Ways to get vectorization

| Approach | Effort | Control |
|---|---|---|
| **Auto-vectorization** (compiler does it) | Lowest | Low |
| **Pragmas / directives** (`#pragma omp simd`) | Low | Medium |
| **Optimized libraries** (BLAS, oneMKL, NumPy, cuBLAS) | Low | Medium |
| **Intrinsics** (`_mm256_add_ps`) | High | High |
| **Assembly** | Highest | Full |

### Auto-vectorization
The compiler turns scalar loops into vector code automatically.
```bash
gcc -O3 -march=native -fopt-info-vec loop.c   # report what got vectorized
```

### Vectorization in Python (NumPy)
Here "vectorization" means **replacing a Python loop with an array operation**:
```python
c = a + b          # vectorized: runs in compiled C, often using SIMD
# vs
for i in range(n): c[i] = a[i] + b[i]   # slow: interpreted loop
```
The gain comes mainly from avoiding Python's per-element overhead, plus SIMD inside the C code. The same idea applies to PyTorch tensor operations.

---

## 4. What blocks vectorization

| Blocker | Example | Why |
|---|---|---|
| **Loop-carried dependency** | `a[i] = a[i-1] + b[i]` | Each element needs the previous result |
| **Pointer aliasing** | `c` and `a` might overlap in memory | Compiler can't prove it's safe (`restrict` helps) |
| **Branches in the loop** | `if (a[i] > 0) ...` | Needs masking; may reduce efficiency |
| **Non-contiguous access** | `a[i*7]` or indirect `a[idx[i]]` | Needs gather/scatter, which is slow |
| **Function calls / complex control flow** | Opaque calls inside the loop | Can't be turned into vector form |
| **Unaligned data** | Data not on a 32/64-byte boundary | Possible penalties on some CPUs |

**Best case:** simple loops, contiguous arrays, independent iterations, no branches.

### Masking (handling branches)
```
if (a[i] > 0) c[i] = a[i]; else c[i] = 0;
-> compute a > 0 for all lanes -> mask
-> blend results using the mask (no real branch)
```
This is the CPU SIMD counterpart of GPU **warp divergence**.

---

## 5. Useful vector features
- **FMA (fused multiply-add):** `a*b + c` in one instruction. The basic building block of matrix multiplication and dot products.
- **Gather / scatter:** load/store from non-contiguous addresses (slower than contiguous loads).
- **Reductions:** combine lanes into one value (e.g. sum of a vector).
- **Vector-length-agnostic ISAs:** ARM SVE and RISC-V Vector let the same binary run on hardware with different vector widths.

---

## 6. Where this connects to your other notes

| Context                | Vectorization looks like                                                                             |                                                                 |
| ---------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| **CPU**                | SIMD units (AVX/NEON), auto-vectorized loops                                                         |                                                                 |
| **GPU**                | Same idea at larger scale through [[Parallelism - ILP TLP DLP and Flynn's Taxonomy                   | SIMT]]: a warp of 32 threads executes each instruction together |
| **TPU / tensor cores** | Whole matrix tiles per instruction via a [[Systolic Array]]                                          |                                                                 |
| **ML / LLM workloads** | Matrix multiplications are highly vectorizable data parallelism, see [[LLM GPU Memory Requirements]] |                                                                 |
| **IBM Z (mainframe)**  | The Vector Facility (z13 and later) provides SIMD instructions on 128-bit vector registers           |                                                                 |

## Performance reality check
- Vector code is only fast if **data arrives fast enough**. Many loops are **memory-bound**: wider vectors don't help if memory bandwidth is the bottleneck.
- Keep data **contiguous** (struct-of-arrays often beats array-of-structs) and **aligned**.
- Always measure with a profiler instead of assuming the loop got vectorized.

> [!note] Key idea
> Vectorization = making one instruction process many data elements at once. It comes from the compiler, libraries, or hand-written intrinsics, and it works best on simple, contiguous, independent loops.

> [!tip] Rule of thumb
> If iteration `i` doesn't depend on iteration `i-1`, and the data is a contiguous array, the loop is probably vectorizable.

Related: [[Parallelism - ILP TLP DLP and Flynn's Taxonomy]] · [[Systolic Array]] · [[GPU vs TPU]] · [[Node vs GPU in HPC]] · [[OpenMP]] · [[BLAS]]