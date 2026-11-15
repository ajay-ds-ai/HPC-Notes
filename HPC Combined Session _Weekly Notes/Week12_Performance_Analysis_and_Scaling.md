# IIT Bombay — HPC for AI/ML: Week 12 Permanent Study Notes
**Course Module:** Performance Analysis, Profiling, Roofline, Scaling Laws & Communication-Computation Overlap  
**Through-Line Benchmark Model:** 7B-Parameter Dense Transformer on NVIDIA H100 SXM GPUs ($\pi = 989\text{ TFLOP/s}$ dense BF16, $\beta_{\text{HBM}} = 3.35\text{ TB/s}$)

---

## 1. Administrative Announcements, Important Links & Reference Material

### Course & Project Administration (from Session 19 & TA Transcripts)
* **HPC Project Form Deadline:** The project registration/topic selection form deadline is being extended pending final query resolutions from **Prof. Shiva** (confirmed by Great Learning coordinator **Kirti**).
* **Infrastructure & Cloud Credits:** Students **will not** receive cloud cost reimbursements or credits for the HPC project. You are encouraged to run scaling and MPI simulations locally on multi-core laptops (`--oversubscribe` if needed) or available institutional clusters.
* **Upcoming Schedule & Diwali Break:** Regular HPC classes run through Saturday, November 14. The TA session overlapping with the Diwali break may be skipped; live demos of deep-dive Nsight Compute (`ncu`) memory charts will resume post-Diwali.
* **TA Session Format Shift:** Following the *AI/ML in Practice* course pattern, TA sessions led by **Dr. Mandar Gurav** and **Sushant** are transitioning from pure Q&A to **hands-on tool and architecture demos** (Nsight Systems, Nsight Compute, MPI profiling).

### Essential Tools & Web Viewers
* **Trace Viewers:** [Perfetto UI (`ui.perfetto.dev`)](https://ui.perfetto.dev) (for Chrome/Kineto JSON traces), TensorBoard PyTorch Profiler plugin.
* **NVIDIA Profiling Suite:** Nsight Systems (`nsys`), Nsight Compute (`ncu` / `ncu-ui`), Data Center GPU Manager (`DCGM`), `nccl-tests` (`all_reduce_perf`).
* **Distributed & CPU Profilers:** Holistic Trace Analysis (`HTA`), `mpiP`, `HPCToolkit`, `TAU`, `Score-P`/`Vampir`, `Darshan` (I/O), `LIKWID`, Intel `VTune` / `Advisor`, AMD `rocprof-compute` (Omniperf), `py-spy`, `Scalene`.

### Primary Academic & Industry References
1. **Roofline Model:** S. Williams, A. Waterman, D. Patterson, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, CACM 52(4), 2009.
2. **Hierarchical GPU Roofline:** C. Yang, T. Kurth, S. Williams, *"Hierarchical Roofline Analysis for GPUs"*, CCPE, 2020.
3. **Scaling Laws & Capacity Planning:**
   * G. Amdahl, *"Validity of the single processor approach to achieving large scale computing capabilities"*, AFIPS, 1967.
   * J. Gustafson, *"Reevaluating Amdahl's Law"*, CACM 31(5), 1988.
   * A. Karp & H. Flatt, *"Measuring Parallel Processor Performance"*, CACM 33(5), 1990.
   * N. Gunther, *Guerrilla Capacity Planning* (Universal Scalability Law), Springer, 2007.
   * A. Grama, A. Gupta, G. Karypis, V. Kumar, *Introduction to Parallel Computing* (Isoefficiency, Ch. 5), 2nd Ed., 1993/2003.
4. **Collectives & Scientific Benchmarking:**
   * R. Thakur, R. Rabenseifner, W. Gropp, *"Optimization of Collective Communication Operations in MPICH"*, IJHPCA, 2005.
   * T. Hoefler, R. Belli, *"Scientific Benchmarking of Parallel Computing Systems"*, SC15.
   * D. Bailey, *"Twelve Ways to Fool the Masses When Giving Performance Results on Parallel Computers"*, 1991.
5. **Deep Learning Systems & Statistical Scaling:**
   * A. Chowdhery et al., *"PaLM: Scaling Language Modeling with Pathways"* (Introduced MFU), 2022.
   * A. Ivanov et al., *"Data Movement Is All You Need: A Case Study on Optimizing Transformers"*, MLSys, 2021.
   * T. Dao et al., *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*, NeurIPS 2022 (and FA-2 2023, FA-3 2024).
   * S. Li et al., *"PyTorch Distributed: Experiences on Accelerating Data Parallel Training"* (DDP Bucketing), VLDB, 2020.
   * P. Goyal et al., *"Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour"*, arXiv:1706.02677, 2017.
   * Y. You et al., *"Large Batch Optimization for Deep Learning: Training BERT in 76 minutes"* (LAMB), ICLR, 2020.
   * S. McCandlish et al., *"An Empirical Model of Large-Batch Training"* (Gradient Noise Scale & $B_{\text{crit}}$), arXiv:1812.06162, 2018.
   * T. Vogels et al., *"PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization"*, NeurIPS, 2019.
   * DeepSeek-AI, *"DeepSeek-V3 Technical Report"* (DualPipe & SM communication budgeting), arXiv:2412.19437, 2024.

### Course Code Repository Vignettes Referenced
* `examples/week1_hpc/timing_correctly.py` — Warm-up, `torch.cuda.synchronize()`, median vs. p95.
* `examples/week1_hpc/profile_pipeline.py` — `cProfile` loader bottleneck & background prefetch thread overlap.
* `examples/week1_hpc/roofline.py` — Empirical CPU Roofline plotting for SAXPY vs. GEMM.
* `examples/week1_hpc/amdahl_gustafson.py` — Speedup/efficiency curve generator.
* `examples/week4_mpi/nonblocking.c` & `data_parallel_sim.py` — `MPI_Iallreduce` overlap with local compute.

---

# Topic 1: Measuring a Training Job, MFU/HFU & The Profiling Toolbox

## 2. Add Anything Important Covered in TA Session Transcripts
* **The Airline Cockpit Analogy for Profilers (Dr. Mandar Gurav):** Profilers (`nsys`, `ncu`) are **data visualization tools, not recommendation engines** or correctness debuggers (use `cuda-sanitizer` for correctness). Like an airline pilot reading 100 cockpit dials over the ocean at 35,000 feet, you must ignore 95% of metrics and read the exact two dials that diagnose your current stall (e.g., Memory Bandwidth % vs. Compute Throughput %).
* **Nsight Systems (`nsys`) Deep-Dive:**
  * Gives the macro timeline view ($t = 0$ to $T_{\text{end}}$) across CPU cores, OS runtime threads, OpenMP threads, MPI calls, and GPU streams.
  * **Unified Memory Page Faults:** In `nsys`, green H2D blocks represent normal/prefetched transfers, whereas **red blocks** on the Unified Memory row indicate **GPU Page Faults**—the kernel tried to access `A[10]`, missed in GPU HBM, stalled the warp, and forced the OS/driver to migrate the 4KB/64KB page over PCIe from CPU DRAM.
  * **Direct Handoff to `ncu`:** Right-clicking a wide/dominant kernel bar in the `nsys` GUI generates the exact CLI command (`ncu --kernel-name ... --launch-skip 4 --launch-count 1`) to inspect that exact invocation.
* **Nsight Compute (`ncu`) Replay Overhead Warning:**
  * Collecting `--set basic` grabs ~200 metrics, whereas `--set full` collects ~8,000 hardware performance counters.
  * Because GPU hardware has a limited number of physical performance counter registers per SM, `ncu` **replays the exact same kernel 20 to 50+ times** to collect all counter groups.
  * **Consequence:** A 5-minute script will take hours and generate multi-gigabyte `.ncu-rep` files that crash the UI if you profile all kernels. **Never run `ncu` on a full training loop**; isolate 1–4 launches of a single target kernel.
* **Multi-GPU Profiling Methodology:** Never run `ncu` across 1,000 GPUs. Use `nsys` first on multi-GPU runs to diagnose load imbalance, stragglers, and exposed NCCL wait times. Since a single CUDA kernel executes within a single GPU, once communication is ruled out, reproduce and optimize the slow kernel on a **single GPU** with `ncu`—the speedup will apply identically across all ranks.

## 3. Intuitive Core Concept (Layman Breakdown)
Imagine running a massive commercial bakery (your GPU cluster) trying to bake 10 million loaves of bread (training to target model quality). 
* **What "Fast" Means:** The business owner only cares about **Time-to-Train** (when are all 10M loaves done?) and **Cost** (how much electricity and oven rent did we pay?). Engineers measure **Step Time** (how long to bake one tray?) and **Throughput** (loaves per second).
* **The Utilisation Trap (`nvidia-smi`):** Suppose the dashboard says the oven is "100% in use." You walk into the kitchen and discover a single bread roll baking in a 500-loaf industrial oven, or the baker standing inside the open oven waiting for flour delivery. That is `nvidia-smi`'s `GPU-Util`—it reports 100% if *even 1 out of 132 Streaming Multiprocessors (SMs)* is running a tiny kernel or a spinning NCCL wait loop!
* **MFU (Model FLOPs Utilisation):** Instead of asking "is the oven turned on?", MFU asks: *"Given the minimum mathematical kneading required to make this dough ($6ND$), what percentage of the oven's theoretical maximum speed did we actually achieve?"* MFU cannot be cheated by busy-waiting or wasteful re-kneading.
* **The Performance-Analysis Loop:** You never guess in HPC. You **1. Model** (calculate the laws-of-physics speed limit), **2. Measure** (time the step accurately with GPU synchronization), **3. Locate** (open a timeline trace to see what the GPU is waiting for), and **4. Fix One Thing** (then re-measure).

## 4. Visual Representation
```text
   THE PERFORMANCE-ANALYSIS LOOP
   +---------------------------+
   | 1. MODEL                  |
   | 6ND, MFU bound, Roofline  |
   +-------------+-------------+
                 |
                 v
   +---------------------------+
   | 2. MEASURE                |
   | Step time (med/p95), MFU  |
   +-------------+-------------+
                 |
                 v
   +---------------------------+
   | 3. LOCATE                 |
   | Profile, Trace, Counters  |
   +-------------+-------------+
                 |
                 v
   +---------------------------+
   | 4. FIX ONE THING          |
   | Then re-measure!          |
   +---------------------------+

   UNOVERLAPPED TRAINING STEP ANATOMY
   +-----------------------------------+
   | [Data]  CPU Read/Tokenise/Collate |
   +-----------------------------------+
                 |
                 v
   +-----------------------------------+
   | [H2D]   PCIe Copy (Pinned Async)  |
   +-----------------------------------+
                 |
                 v
   +-----------------------------------+
   | [Fwd]   GPU Forward (2N FLOP/tok) |
   +-----------------------------------+
                 |
                 v
   +-----------------------------------+
   | [Bwd]   GPU Backward (4N FLOP/tok)|
   +-----------------------------------+
                 |
                 v
   +-----------------------------------+
   | [Comm]  All-Reduce Gradients      |
   +-----------------------------------+
                 |
                 v
   +-----------------------------------+
   | [Opt]   Memory-Bound Weight Step  |
   +-----------------------------------+
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS & SMF Records:**
  * `nvidia-smi` `GPU-Util` is like checking if a z/OS LPAR has *any* active address space dispatched, even if it is an IEFBR14 dummy job or a spin-loop.
  * **MFU** is directly analogous to **z/OS Workload Manager (WLM) Velocity & Effective MIPS** Delivering Business Transactions per second, while **DCGM metrics (`SM_ACTIVE`, `PIPE_TENSOR_ACTIVE`)** map to **RMF (Resource Measurement Facility) / SMF Type 70 CPU Activity records** and **CPU MF (Measurement Facility)** hardware counters.
* **CICS Transaction Processing & Response Time Breakdown:**
  * The Step-Time Equation ($T_{\text{step}} = T_{\text{data}}^{\text{exposed}} + T_{\text{compute}} + T_{\text{comm}}^{\text{exposed}} + T_{\text{optimizer}} + T_{\text{idle}}$) is identical to dissecting a **CICS Transaction Response Time** into `DISP` (CPU Dispatch time), `FCIOWTT` (File Control VSAM I/O wait $\leftrightarrow T_{\text{data}}$), `IRIOWTT` (Inter-Region/MRO link wait $\leftrightarrow T_{\text{comm}}$), and `DSCHMDLY` (Dispatcher TCB switch delay $\leftrightarrow T_{\text{idle}}$ launch gaps).
* **Enterprise Java (JVM):**
  * **Warm-up steps** in PyTorch (`range(10)`) before timing mirror **JVM Tiered Compilation (C1 $\to$ C2 JIT warm-up)** and heap expansion in JMH (`@Warmup(iterations = 10)`).
  * Calling `.item()` or `print(loss)` inside a training loop is equivalent to calling `System.gc()` or doing a blocking synchronous `Future.get()` inside a reactive Netty event-loop thread—it drains the entire asynchronous pipeline.
  * **Sampling vs. Tracing vs. Counters:** `py-spy` $\leftrightarrow$ **Async-Profiler / JFR (Java Flight Recorder)** (low overhead stack sampling); `nsys` / Kineto $\leftrightarrow$ **OpenTelemetry / Jaeger distributed tracing** (high volume, exact span timestamps); `ncu` $\leftrightarrow$ **Linux `perf stat` / Intel VTune** (hardware PMU counters, massive replay slowdown).

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 What Does "Fast" Mean? (The Six Metrics)
| Metric | Unit | What Question It Answers |
| :--- | :--- | :--- |
| **Time-to-train** (to target quality) | hours | What the business actually pays for |
| **Throughput** | tokens/s, samples/s | How fast the hardware chews through raw data |
| **Step time** ($T_{\text{step}}$) | s/step | What engineers profile and optimize |
| **MFU / HFU** | % of peak $\text{FLOP/s}$ | How well you utilize the silicon's compute capability |
| **Scaling efficiency** ($E(p)$) | % of ideal | How effectively you utilize *additional* silicon |
| **Cost / Energy** | $, kWh per run | What the finance and facilities teams ask |

> **Critical Insight:** Metrics can disagree! Doubling global batch size $B$ can double throughput ($\text{tokens/s}$) while *lengthening* time-to-train if the model requires more optimization steps to converge.

### 6.2 The Step-Time Equation
$$T_{\text{step}} = T_{\text{data}}^{\text{exposed}} + T_{\text{compute}} + T_{\text{comm}}^{\text{exposed}} + T_{\text{optimizer}} + T_{\text{idle}}$$
* **Exposed Time:** Only the duration not hidden behind concurrent execution counts. A $2\text{ s}$ `all-reduce` executing completely under the backward pass contributes $0\text{ s}$ to $T_{\text{comm}}^{\text{exposed}}$.
* **$T_{\text{compute}}$:** Decomposes into compute-bound kernels (GEMMs, FlashAttention) and memory-bound kernels (LayerNorm, activations).
* **$T_{\text{idle}}$:** Kernel-launch gaps, implicit host synchronizations (`.item()`, `print(loss)`), and waiting at barriers for straggler ranks.

### 6.3 First-Principles FLOP Budget: The $6ND$ Rule & Ideal Step Time
For a dense Transformer with $N$ parameters trained on $D$ tokens (where sequence length $s \ll 6d_{\text{model}}$, making the $O(s^2)$ attention term negligible compared to linear projections):
* **Forward Pass:** $\approx 2N\text{ FLOPs/token}$ (one multiply + one add per weight per token).
* **Backward Pass:** $\approx 4N\text{ FLOPs/token}$ ($2N$ for activation gradients $\frac{\partial L}{\partial X}$ + $2N$ for weight gradients $\frac{\partial L}{\partial W}$).
* **Total Training Compute:**
$$C \approx 6ND \text{ FLOPs}$$
* **Ideal Step Time ($T_{\text{ideal}}$):** On $p$ GPUs, each with dense peak throughput $\pi$ ($\text{FLOP/s}$) at the training precision, processing a global batch of $B$ tokens per step:
$$T_{\text{ideal}} = \frac{6NB}{p \cdot \pi}$$

### 6.4 MFU (Model FLOPs Utilisation) vs. HFU (Hardware FLOPs Utilisation)
$$\text{MFU} = \frac{\text{Model FLOPs per step} / T_{\text{step}}}{p \cdot \pi} = \frac{6N \cdot (\text{tokens/s})}{p \cdot \pi} = \frac{T_{\text{ideal}}}{T_{\text{step}}}$$
* **MFU:** Counts strictly the $6NB$ mathematical FLOPs required by the forward+backward algorithm. Implementation-independent.
* **HFU:** Counts FLOPs actually executed on the hardware, including activation checkpointing recomputation (which adds another forward pass of $\approx 2N$ per token $\implies \approx 8N\text{ FLOPs/token}$). Thus, $\text{HFU} > \text{MFU}$ when activation checkpointing is active.
* **Peak $\pi$ Rule:** Always use the **dense peak** of the precision you train in (e.g., $989\text{ TFLOP/s}$ for H100 BF16), *never* the $2\times$ 2:4 structured sparsity marketing number ($1979\text{ TFLOP/s}$).

| MFU Range | Diagnostic Interpretation for Large-Model Pre-Training |
| :--- | :--- |
| **$< 20\%$** | Something is badly broken: data loader starvation, host syncs, launch overhead, or unoverlapped communication. |
| **$30\% - 45\%$** | Reasonable, well-configured distributed training run. |
| **$45\% - 60\%$** | Excellent; heavily tuned software stack on large models. |

### 6.5 Worked Example: Through-Line 7B Transformer on 64 H100s
* **Given:** $N = 7 \times 10^9$ parameters, global batch $B = 1024 \text{ seqs} \times 4096 \text{ tok/seq} = 4.19\times 10^6\text{ tokens}$, $p = 64\text{ H100s}$ ($\pi = 989 \times 10^{12}\text{ FLOP/s}$), measured median step time $T_{\text{step}} = 6.5\text{ s}$.
* **Step 1 (Ideal Step Time):**
$$T_{\text{ideal}} = \frac{6 \times (7 \times 10^9) \times (4.19 \times 10^6)}{64 \times (989 \times 10^{12})} = \frac{1.76 \times 10^{17}}{6.33 \times 10^{16}} \approx 2.78\text{ s}$$
* **Step 2 (Throughput & MFU):**
$$\text{Throughput} = \frac{4.19 \times 10^6\text{ tokens}}{6.5\text{ s}} \approx 645\text{k tokens/s} \quad (10.1\text{k tokens/s/GPU})$$
$$\text{MFU} = \frac{T_{\text{ideal}}}{T_{\text{step}}} = \frac{2.78\text{ s}}{6.5\text{ s}} \approx 42.8\% \approx 43\%$$

### 6.6 Reading a Timeline: Five Diagnostic Patterns
| What You See in `nsys` / Perfetto | Root Cause Diagnosis | First Engineering Fix |
| :--- | :--- | :--- |
| Gaps on the GPU stream at the start of every step | **Data-starved** ($T_{\text{data}}^{\text{exposed}} > 0$) | Increase `num_workers`, `pin_memory=True`, async background prefetch |
| Many tiny GPU kernels with microsecond gaps between them | **Launch / CPU-bound** | Larger micro-batch, `torch.compile`, CUDA Graphs |
| GPU goes completely idle right after `cudaStreamSynchronize` | **Hidden host sync** | Remove `.item()`, `print(loss)`, `.cpu()`, or Python `if` on GPU tensors inside loop |
| Long NCCL kernel running *after* backward compute ends | **Exposed communication** | Enable overlap, tune `bucket_cap_mb`, `no_sync()`, BF16 gradient compression |
| Ranks finish backward pass at noticeably different timestamps | **Stragglers / Load Imbalance** | Pad/pack sequences evenly across ranks, run node health check (`nccl-tests`, thermal check) |

## 7. Practical Code / Syntax Vignette

### 7.1 Accurate GPU Timing with CUDA Events & Distributed Barrier
```python
import statistics
import torch
import torch.distributed as dist


def benchmark_training_step(train_step_fn, warmup_steps=10, active_steps=50):
  # CUDA Events record timestamps directly on the GPU command stream
  start_ev = torch.cuda.Event(enable_timing=True)
  end_ev = torch.cuda.Event(enable_timing=True)

  # 1. Warm-up: absorbs JIT compilation, cuBLAS autotuning, and allocator growth
  for _ in range(warmup_steps):
    train_step_fn()
  torch.cuda.synchronize()

  times_ms = []
  for _ in range(active_steps):
    if dist.is_initialized():
      dist.barrier()  # Align ranks before starting timer

    start_ev.record()
    train_step_fn()
    end_ev.record()

    # CRITICAL: Wait for async GPU kernels to finish before reading elapsed time
    torch.cuda.synchronize()
    step_ms = start_ev.elapsed_time(end_ev)

    # In distributed runs, the step is as slow as the slowest rank
    if dist.is_initialized():
      t_tensor = torch.tensor([step_ms], device="cuda")
      dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
      step_ms = t_tensor.item()

    times_ms.append(step_ms)

  med_ms = statistics.median(times_ms)
  p95_ms = statistics.quantiles(times_ms, n=20)[18]
  return med_ms, p95_ms
```

### 7.2 PyTorch Profiler (Kineto) & Nsight Systems (`nsys`) + `ncu` Workflow
```python
import torch.cuda.nvtx as nvtx
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

# --- A. PyTorch Kineto Scheduled Profiling (Wait 1, Warmup 2, Active 3) ---
activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
prof_sched = schedule(wait=1, warmup=2, active=3, repeat=1)

with profile(
    activities=activities,
    schedule=prof_sched,
    on_trace_ready=tensorboard_trace_handler(f"./traces/rank{rank}"),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
  for step, batch in enumerate(loader):
    train_step(batch)
    prof.step()  # Advances the profiler state machine
    if step >= 6:
      break

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

# --- B. NVTX Annotations for Nsight Systems ---
torch.cuda.cudart().cudaProfilerStart()
for step, batch in enumerate(loader):
  nvtx.range_push(f"step_{step}")
  nvtx.range_push("forward")
  loss = model(batch)
  nvtx.range_pop()
  nvtx.range_push("backward")
  loss.backward()
  nvtx.range_pop()
  nvtx.range_push("optimizer")
  opt.step()
  opt.zero_grad(set_to_none=True)
  nvtx.range_pop()
  nvtx.range_pop()
torch.cuda.cudart().cudaProfilerStop()
```
```bash
# CLI 1: Nsight Systems multi-rank timeline capture bounded by cudaProfilerApi
nsys profile -t cuda,nvtx,osrt,cudnn,cublas \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o trace_%q{SLURM_PROCID} python train.py

# CLI 2: Nsight Compute single-kernel hardware counter inspection
ncu --set full -k regex:gemm --launch-skip 20 --launch-count 1 \
  -o gemm_report python bench_linear.py
ncu --import gemm_report.ncu-rep --page details --section SpeedOfLight
```

## 8. Pitfalls & Gotchas
1. **Timing Asynchronous Launches with `time.time()`:** Calling `time.time()` around `model(x)` without `torch.cuda.synchronize()` only measures the CPU overhead of enqueuing kernels into the CUDA stream ($\sim 0.3\text{ ms}$), not the actual GPU execution ($\sim 100\text{ ms}$).
2. **The Observer Effect:** Profilers inject synchronization barriers, disable stream overlap, or replay kernels (`ncu` causes $10\times$–$100\times$ slowdown). Always validate final wall-clock speedups with all profilers completely turned off.
3. **Confusing Within-Run vs. Between-Run Variance:** Thermal throttling and variable sequence lengths cause step-to-step variance; SLURM node allocation topology and noisy fabric neighbors cause run-to-run variance. Lock GPU clocks (`nvidia-smi -lgc`) where permitted and report median + IQR/p95 across multiple allocations.
4. **Gaming MFU with Sparse Peaks or Checkpointing FLOPs:** Using HFU (which includes recomputation) as your numerator or sparse FP8 peaks as your denominator distorts cross-cluster comparisons.

## 9. HPC Scorecard
* **Importance: 10/10** — Without accurate timing, MFU baselines, and timeline trace literacy, every subsequent optimization is blind guesswork.
* **Difficulty: 6/10** — The math ($6ND$) is elementary algebra, but mastering multi-rank `nsys` traces and avoiding hidden host synchronizations requires disciplined engineering habits.

---

# Topic 2: The Roofline Model (Compute, Memory, Hierarchical & Network Rooflines)

## 2. Add Anything Important Covered in TA Session Transcripts
* **Reading Nsight Compute (`ncu`) Roofline & Memory Charts (Dr. Mandar Gurav):**
  * In `ncu-ui`, before even opening the Roofline chart, inspect the **GPU Speed Of Light Throughput** bars: if **Memory [%] is $99.71\%$** and **Compute (SM) [%] is $51.4\%$**, the kernel is physically **saturating the memory roof** (its dot sits right on the slanted memory-bandwidth line).
  * **When a Memory-Bound Kernel is at 99% Bandwidth:** You **cannot** get more memory bandwidth from the hardware. Your only options in `ncu`'s *Memory Workload Analysis* section are to check **L1/TEX and L2 Cache Hit Rates and Useful Bytes** (e.g., if L2 hit rate is 100% but only 44% of fetched cache-line bytes are actually used due to strided/uncoalesced access, restructuring memory layout to hit 80% useful bytes will directly speed up the kernel) or **fuse the kernel** with adjacent operators so it never touches HBM.
* **Prefill vs. Decode Disaggregation & Multi-Tier KV-Cache Storage Hierarchy (TA Session):**
  * Because Batch-1 LLM Decode has an arithmetic intensity of $I \approx 1\text{ FLOP/byte}$ (hopelessly memory-bound) while Prefill processes thousands of tokens in parallel (compute-bound), modern production inference (e.g., **vLLM**) **disaggregates Prefill and Decode onto separate GPU pools**.
  * **Multi-Tier KV Cache Hierarchy ($G_1 \to G_4$):** Prefill nodes write KV caches and Decode nodes read them across a storage hierarchy:
    * **$G_1$:** GPU HBM (fastest, smallest capacity).
    * **$G_2$:** Host CPU DRAM (connected via NVLink-C2C on Grace-Blackwell GB200 or PCIe Gen5).
    * **$G_3$ / $G_{3.5}$:** Local NVMe SSDs / clustered node SSDs.
    * **$G_4$:** Network-attached JBOF (Just a Bunch of Flash) or JBOD (SATA HDDs for cold cache) connected via **NVIDIA BlueField-3 / BlueField-4 DPUs** and **NIXL (NVIDIA Inference Transfer Library)** bypassing the host CPU.
  * **The Recompute vs. Fetch Roofline Trade-off:** A routing layer sits in between to compare $T_{\text{fetch}} = \frac{Q_{\text{KV}}}{\beta_{\text{storage\_tier}}}$ against $T_{\text{recompute}} = \frac{W_{\text{prefill}}}{\pi_{\text{GPU}}}$. If fetching cold KV cache from remote storage takes $>100\text{ ms}$, it is faster to simply recompute the prefill on the GPU!
  * **Push vs. Pull KV Transfer:** Traditional disaggregated stacks had Prefill nodes *push* KV caches to Decode nodes; recent vLLM optimizations switch to a **Pull model** where Decode nodes proactively issue RDMA pull requests as soon as scheduling is known.
* **From Kernel Fusion to "Mega-Kernels" (TA Session):**
  * Beyond standard `torch.compile` fusion of 2–3 element-wise ops, frontier inference engineers are now using coding agents (like Claude Code) to synthesize **12,000+ line CUDA "Mega-Kernels"** (e.g., for the Kimi K2/K3 model in vLLM) that fuse an entire decode block into a single persistent kernel, yielding a massive **$1.8\times$ ($80\%$) decode throughput speedup** by keeping intermediates in SRAM/registers and eliminating launch overheads.
* **Session 20 Transcript Clarifications (Prof. Olympus):**
  * **Why FLOP/byte matters to ML Engineers (Harsh Mehta Q&A):** Even though models are judged in $\text{tokens/s}$, the ALU cannot add or multiply numbers until operands arrive from HBM across the memory bus. Thus, time is bounded by $\max(W/\pi, Q/\beta)$.
  * **Why Tensor Parallelism (TP=8) Lowers Arithmetic Intensity:** Splitting a GEMM's output dimension 8 ways means each GPU still reads the full input activation $B \times d$, while weight and output matrices shrink by $8\times$. For $B=8192, d=4096$, $I$ drops from $\sim 1600$ down to $\sim 400\text{ FLOP/byte}$, pushing the GEMM dangerously close to the H100 ridge ($295$) while adding intra-layer collective communication!

## 3. Intuitive Core Concept (Layman Breakdown)
Think of a GPU as a master chef (**Compute Units / Tensor Cores**, $\pi$) chopping vegetables delivered on a conveyor belt (**Memory Bandwidth**, $\beta$) from a walk-in freezer (**HBM Memory**).
* **Arithmetic Intensity ($I = W / Q$):** How many knife chops ($W$ FLOPs) does the chef perform for every 1 pound of vegetables ($Q$ bytes) delivered on the belt?
* **Memory-Bound ($I < I^*$):** If the recipe is "wash and plate lettuce" (SAXPY, LayerNorm, Residual Add), the chef does 1 chop per pound ($I \approx 0.17 - 2$). The chef finishes in a microsecond and stands idle 99% of the time waiting for the slow conveyor belt. Buying a chef who chops twice as fast does **zero good**; you must either speed up the belt (buy H200 instead of H100) or **fuse recipes** (wash, chop, dress, and plate the lettuce while it is already on the cutting board so it doesn't go back and forth to the freezer 3 times!).
* **Compute-Bound ($I > I^*$):** If the recipe is "carve intricate radish sculptures" (large-batch Matrix Multiplication / GEMM), the chef performs 1,000 chops per pound of radish. Now the conveyor belt is backed up with plenty of radishes, and the bottleneck is purely how fast the chef's hands can move ($\pi$).
* **The Network Roofline:** Replace the freezer conveyor belt with the **delivery truck driving between different kitchen buildings** ($\beta_{\text{net}}$ over NVLink or InfiniBand). If the chefs finish cooking a batch faster than the trucks can exchange recipe notes (gradients), even driving the trucks while the chefs cook (**overlap**) cannot prevent the chefs from waiting!

## 4. Visual Representation
```text
   LOG-LOG ROOFLINE MODEL (H100 BF16)
   P (TFLOP/s)
   1000 +------------------==================
        |                 /:    GEMM (B=4096)
    100 +               /  :
        |             /    : <- Ridge I*=295
     10 +           /      :    (pi / beta)
        |   LayerNorm      :
      1 +   /              :
        | / Residual Add   :
    0.1 +------------------+-----------------
       0.1     1     10   100   1000   10000
          Arithmetic Intensity I (FLOP/byte)

   KERNEL FUSION (RAISING INTENSITY I)
   Unfused (6 HBM Passes -> Low I):
   +----------------------------------------+
   | HBM -> [Bias] -> HBM                   |
   | HBM -> [GELU] -> HBM                   |
   | HBM -> [Drop] -> HBM                   |
   +----------------------------------------+
                       |
                       v
   Fused in Registers (2 HBM Passes -> 3x I):
   +----------------------------------------+
   | HBM -> [Bias -> GELU -> Drop] -> HBM   |
   +----------------------------------------+
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS Batch vs. I/O Subsystem:**
  * A **Memory-Bound GPU Kernel** ($I \ll I^*$) is identical to a **z/OS COBOL Batch Job** doing sequential read-modify-write over millions of 80-byte VSAM records: the z16 CP sits at 5% utilization waiting on **FICON channel paths (CHPIDs)** and DS8000 storage controllers ($\beta$).
  * **Kernel Fusion** is the exact equivalent of **Pipeline Chaining / In-Memory Record Processing** in DFSORT or combining three sequential batch steps that write intermediate `DISP=(NEW,PASS)` temporary datasets to DASD into a single in-memory pass.
  * **FlashAttention (Tiling into SRAM)** maps directly to **Db2 Buffer Pool Tuning & High-Speed Coupling Facility (CF) Cache Structures**: keeping the active working set ($Q, K, V$ tiles) inside processor cache/SRAM so intermediate cartesian joins ($S = QK^\top$) never spill to physical DASD/HBM.
* **Enterprise Java & Microservices:**
  * **The Network Roofline ($I_{\text{net}} = 1.5t$)** mirrors **Microservice Serialization/Network Overhead vs. Local CPU Compute**: if a Java service spends $20\text{ ms}$ serializing protobuffers over a $10\text{ GbE}$ link to perform $0.5\text{ ms}$ of business logic, async `CompletableFuture` calls cannot save throughput because the NIC is saturated.

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 Arithmetic Intensity & The Fundamental Roofline Bound
* **Arithmetic Intensity ($I$):**
$$I = \frac{W}{Q} = \frac{\text{Floating-point operations performed (FLOPs)}}{\text{Bytes moved between processor and a given memory level}} \quad [\text{FLOP/byte}]$$
* **Three Subtleties of $Q$:**
  1. $Q$ is **actual memory traffic** at a specific hierarchy level (e.g., HBM), not the static array size. Re-reading an evicted tensor pays the byte cost twice.
  2. $I$ depends on **precision**: switching FP32 (4B) $\to$ BF16 (2B) halves $Q$ and doubles $I$.
  3. **Algorithmic $I$** (hand-counted assuming infinite cache) is an upper bound; **Measured $I$** (via `ncu` hardware counters) captures cache misses and register spills.
* **Example — FP32 SAXPY ($y \leftarrow \alpha x + y$):**
  Per element: $2\text{ FLOPs}$ (1 mul, 1 add); reads $x$ (4B), reads $y$ (4B), writes $y$ (4B) $\implies Q = 12\text{ bytes}$.
$$I_{\text{SAXPY}} = \frac{2}{12} \approx 0.17\text{ FLOP/byte}$$
* **Roofline Bound & Ridge Point ($I^*$):**
  Given peak compute $\pi$ ($\text{FLOP/s}$) and peak bandwidth $\beta$ ($\text{byte/s}$), assuming perfect overlap of compute and memory transfers:
$$T \ge \max\left(\frac{W}{\pi}, \frac{Q}{\beta}\right) \implies P = \frac{W}{T} \le \min(\pi, \beta \cdot I)$$
  The sloped memory roof ($P = \beta I$, slope $1$ on log-log axes) intersects the flat compute roof ($P = \pi$) at the **Ridge Point**:
$$I^* = \frac{\pi}{\beta}$$
  * If $I < I^*$: **Memory-bound** ($P \le \beta I$).
  * If $I > I^*$: **Compute-bound** ($P \le \pi$).

### 6.2 Ridge Points of Modern AI Accelerators (Dense BF16)
| Accelerator SKU (Dense BF16) | Peak Compute $\pi$ ($\text{TFLOP/s}$) | HBM Bandwidth $\beta$ ($\text{TB/s}$) | Ridge Point $I^* = \pi/\beta$ ($\text{FLOP/byte}$) |
| :--- | :---: | :---: | :---: |
| **NVIDIA A100 SXM 80GB** | $312$ | $2.04$ | $\approx 150$ |
| **NVIDIA H100 SXM 80GB** | $989$ | $3.35$ | $\approx 295$ |
| **NVIDIA H200 SXM 141GB** | $989$ | $4.80$ | $\approx 205$ |
| **NVIDIA B200 (Blackwell)** | $\approx 2250$ | $8.00$ | $\approx 280$ |
| **AMD Instinct MI300X** | $\approx 1300$ | $5.30$ | $\approx 245$ |

### 6.3 Step-by-Step Derivation: Arithmetic Intensity of a Linear Layer (The Batch-Size Lever)
Consider a linear projection $Y_{B \times d_{\text{out}}} = X_{B \times d_{\text{in}}} W_{d_{\text{in}} \times d_{\text{out}}}$ in BF16 ($2\text{ bytes/element}$), where $B$ is the **total number of tokens** in the micro-batch:
1. **Total FLOPs ($W$):** Each of the $B \times d_{\text{out}}$ output elements requires a dot product of length $d_{\text{in}}$ ($d_{\text{in}}$ multiplies + $d_{\text{in}}$ adds $= 2d_{\text{in}}\text{ FLOPs}$):
$$W = 2 B d_{\text{in}} d_{\text{out}}$$
2. **Minimum HBM Bytes Moved ($Q$):** Read $X$ ($2 B d_{\text{in}}$), read $W$ ($2 d_{\text{in}} d_{\text{out}}$), write $Y$ ($2 B d_{\text{out}}$):
$$Q = 2\left(B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}}\right)$$
3. **Square Layer Simplification ($d_{\text{in}} = d_{\text{out}} = d$):**
$$I = \frac{2 B d^2}{2(2Bd + d^2)} = \frac{B d}{2B + d} = \begin{cases} \approx B & \text{when } B \ll d \text{ (small batch / LLM decode)} \\ \approx \frac{d}{2} & \text{when } B \gg d \text{ (large training micro-batch)} \end{cases}$$
4. **Threshold Tokens to Hit Compute-Bound on H100 ($I^* = 295, d = 4096$):**
$$\frac{B \cdot 4096}{2B + 4096} \ge 295 \implies 4096 B \ge 590 B + 1,208,320 \implies 3506 B \ge 1,208,320 \implies B \ge 345\text{ tokens}$$

### 6.4 Where Training Time Actually Goes & FlashAttention
* **The BERT Paradox (Ivanov et al., MLSys 2021):** Tensor contractions (GEMMs) account for **$99.8\%$ of FLOPs** but only **$\approx 61\%$ of runtime**. Normalization and element-wise ops account for **$0.2\%$ of FLOPs** yet consume **$\approx 39\%$ of runtime** because they execute at $\le 1\%$ of peak FLOP/s ($I \approx 0.17 - 2$).
* **LayerNorm vs. GEMM Time Comparison:** LayerNorm on a $16 \times 4096 \times 4096$ BF16 activation ($0.5\text{ GB}$ read + $0.5\text{ GB}$ write $= 1.0\text{ GB}$) takes $\frac{1.0\text{ GB}}{3.35\text{ TB/s}} \approx 0.30 - 0.32\text{ ms}$—the exact same wall-clock time as a GEMM executing **$\sim 300\text{ GFLOPs}$**!
* **FlashAttention IO-Awareness:** Standard attention materializes $S = QK^\top$ ($s \times s$) and $P = \text{softmax}(S)$ to HBM ($\Theta(s^2)$ HBM traffic). FlashAttention tiles $Q, K, V$ into on-chip SRAM, maintains online running max $m(x)$ and running sum $\ell(x)$ to compute exact softmax in one SRAM pass, and **recomputes $S$ during the backward pass** rather than reading it from HBM. Extra FLOPs $\implies$ vastly fewer HBM bytes $\implies$ much faster runtime.

### 6.5 Ceilings Below the Roof & Hierarchical Roofline
* **Hierarchical Bandwidths:** $\beta_{\text{registers}} > \beta_{\text{L1/SMEM}} > \beta_{\text{L2}} > \beta_{\text{HBM}} > \beta_{\text{PCIe}} > \beta_{\text{network}}$. Each level $L \in \{\text{L1, L2, HBM}\}$ defines its own $I_L = W / Q_L$.
* **Hardware Ceilings Below Peak:**
  * *No Tensor Cores:* Using FP32 without TF32 drops compute roof by $8\times - 16\times$.
  * *Tile / Wave Quantisation:* Matrix dims ($B, d, V_{\text{vocab}}$) not divisible by $64$ or $128$ leave partially empty tiles or idle SMs on the last wave. Always pad vocab size to a multiple of $64$.
  * *Low Occupancy / Uncoalesced Access:* High register pressure, shared memory bank conflicts, or non-contiguous transposed tensors prevent reaching peak $\beta$.

### 6.6 The Network Roofline & Data-Parallel Communication Intensity
Replace HBM with the network interconnect ($\beta_{\text{net}}$ bus bandwidth per GPU):
$$I_{\text{net}} = \frac{\text{FLOPs per step per GPU}}{\text{Bytes sent over the network per step per GPU}}, \quad I_{\text{net}}^* = \frac{\pi}{\beta_{\text{net}}}$$
For **Data Parallelism (DDP)** with $t$ tokens per GPU per step and $N$ parameters (BF16 gradients $= 2N$ bytes):
* **Compute per GPU:** $W_{\text{GPU}} = 6 N t\text{ FLOPs}$.
* **Ring All-Reduce Traffic per GPU:** Sends $2\frac{p-1}{p} \cdot (2N) \approx 4N\text{ bytes}$.
* **Communication Intensity of DP:**
$$I_{\text{net}} = \frac{6 N t}{4 N} = 1.5 t \text{ FLOP/byte} \quad (\text{Independent of model size } N!)$$
* **Minimum Tokens per GPU ($t$) Required so Compute $\ge$ Comm ($1.5t \ge \pi / \beta_{\text{net}}$):**

| Interconnect Fabric ($\beta_{\text{net}}$ per GPU) | Network Ridge $I_{\text{net}}^*$ (at $989\text{ TF}$) | Min Tokens/GPU $t$ at Peak ($\pi = 989\text{ TF}$) | Min Tokens/GPU $t$ at $40\%$ MFU ($\pi_{\text{eff}} = 400\text{ TF}$) |
| :--- | :---: | :---: | :---: |
| **NVLink 4 Intra-Node** ($450\text{ GB/s}$) | $\approx 2,200$ | $\ge 1,465$ | $\ge 595$ |
| **8x 400Gb/s Rail-Optimised Fabric** ($400\text{ GB/s}$) | $\approx 2,500$ | $\ge 1,650$ | $\ge 670$ |
| **Single 400Gb/s NIC / Congested** ($50\text{ GB/s}$) | $\approx 19,800$ | $\ge 13,200$ | $\ge 5,300$ |

## 7. Practical Code / Syntax Vignette
```python
import time
import numpy as np


def measure_empirical_roofline(n_mat=4000, n_vec=40_000_000):
  """Empirical CPU Roofline benchmark for SAXPY (memory-bound) vs GEMM (compute-bound)."""
  # 1. SAXPY: y = a * x + y (FP32 = 4 bytes)
  x = np.ones(n_vec, dtype=np.float32)
  y = np.ones(n_vec, dtype=np.float32)
  alpha = np.float32(2.5)

  # Warm-up
  y += alpha * x
  t0 = time.perf_counter()
  for _ in range(5):
    y += alpha * x
  dt_saxpy = (time.perf_counter() - t0) / 5.0

  flops_saxpy = 2.0 * n_vec
  bytes_saxpy = 3.0 * 4.0 * n_vec  # Read x, Read y, Write y
  ai_saxpy = flops_saxpy / bytes_saxpy  # 0.167 FLOP/byte
  gflops_saxpy = (flops_saxpy / dt_saxpy) / 1e9
  bw_gbs = (bytes_saxpy / dt_saxpy) / 1e9  # Empirical stream bandwidth beta

  # 2. GEMM: C = A @ B (FP32)
  A = np.random.randn(n_mat, n_mat).astype(np.float32)
  B = np.random.randn(n_mat, n_mat).astype(np.float32)
  _ = A @ B  # Warm-up
  t0 = time.perf_counter()
  C = A @ B
  dt_gemm = time.perf_counter() - t0

  flops_gemm = 2.0 * (n_mat**3)
  bytes_gemm = 3.0 * 4.0 * (n_mat**2)
  ai_gemm = flops_gemm / bytes_gemm  # n_mat / 6 FLOP/byte
  gflops_gemm = (flops_gemm / dt_gemm) / 1e9  # Empirical compute peak pi

  ridge_ai = gflops_gemm / bw_gbs
  print(f"Measured BW (beta): {bw_gbs:.1f} GB/s | Peak GEMM (pi): {gflops_gemm:.1f} GFLOP/s")
  print(f"Empirical Ridge Point I*: {ridge_ai:.1f} FLOP/byte")
  print(f"SAXPY -> AI: {ai_saxpy:.2f}, Achieved: {gflops_saxpy:.2f} GFLOP/s (Memory-Bound)")
  print(f"GEMM  -> AI: {ai_gemm:.1f}, Achieved: {gflops_gemm:.2f} GFLOP/s (Compute-Bound)")


if __name__ == "__main__":
  measure_empirical_roofline()
```

## 8. Pitfalls & Gotchas
1. **Optimizing a Memory-Bound Kernel Already at 95% Roof:** If `LayerNorm` achieves $95\%$ of $\beta I$, hand-tuning its CUDA assembly can yield at most $1.05\times$. The *only* way to speed it up significantly is **kernel fusion** (`torch.compile`), which eliminates the HBM read/write passes ($Q$) and shifts the fused kernel right on the roofline.
2. **The Faster-GPU Network Paradox:** Upgrading kernels from $30\%$ to $50\%$ MFU (increasing achieved $\pi_{\text{eff}}$) *raises* the network ridge $I_{\text{net}}^* = \pi_{\text{eff}}/\beta_{\text{net}}$, making it **harder** to hide gradient communication behind computation!
3. **Ignoring Kernel Launch Latency on Small Shapes:** A GEMM with $B=32$ tokens takes microseconds; a $5\ \mu\text{s}$ CPU launch overhead keeps it far below *both* the memory and compute roofs (latency-bound).

## 9. HPC Scorecard
* **Importance: 10/10** — The single most important mental model in GPU/AI systems engineering. Dictates whether to fuse ops, increase micro-batch size, quantize weights, or upgrade interconnect fabrics.
* **Difficulty: 7/10** — Deriving $I = \frac{Bd}{2B+d}$ and $I_{\text{net}} = 1.5t$ requires careful byte/FLOP accounting, and reading multi-level hierarchical rooflines takes practice.

---

# Topic 3: Amdahl's Law, Gustafson's Law, Karp-Flatt, USL & Statistical Efficiency

## 2. Add Anything Important Covered in TA Session Transcripts
* **The "Free Cloud GPUs" Thought Experiment (Prof. Olympus, Session 20):**
  * Naive intuition says: *"Even if Amdahl's Law caps my speedup at $1/s$, adding more GPUs will at worst flatten the curve, so if cloud GPUs are free, more is always faster."*
  * **Why This Fails in Reality:** Real distributed systems have overheads $c(p)$ that **grow with $p$** (ring latency $\propto p$, tree collectives $\propto \log_2 p$, stragglers $\propto \sqrt{2\ln p}$). Because $c(p)$ increases monotonically while parallel work $\frac{1-s}{p}$ diminishes, the total time curve $T(p)$ hits a minimum at $p^*$ and then **bends upward** (speedup curves downward—retrograde scaling). Even if 128 GPUs are 100% free of charge, running on 128 GPUs can take *longer* in wall-clock time than running on 64 GPUs!
* **Baseline Integrity & Legitimate Superlinear Speedup (Session 20):**
  * $T(1)$ **must** be the fastest possible sequential algorithm, never your parallel MPI/DDP code executed with `np=1` (which carries synchronization/bucketing overhead and artificially inflates $S(p)$).
  * **When $E(p) > 1$ (Superlinear Speedup) is Real:** As you partition a problem across $p$ processors, the per-worker working set shrinks until it suddenly fits entirely inside L2/L3 cache or GPU SRAM instead of spilling to DRAM/HBM. Always verify thrice for timing bugs before claiming cache-induced superlinearity.
* **When Gustafson's Optimism Evaporates (Session 20):**
  * Gustafson's Law assumes the serial part $s$ stays constant in time as problem size scales with $p$ (true for rank-0 step logging). However, if the serial work scales with dataset size—such as building or loading a monolithic global dataset index in memory before training—then $s$ grows with $p$ and Gustafson's linear scaling collapses.

## 3. Intuitive Core Concept (Layman Breakdown)
* **Amdahl's Law (Fixed-Size Task / Strong Scaling):** Suppose it takes 1 hour to prepare a banquet: 6 minutes ($s = 10\%$) for the head chef to unlock the kitchen and preheat the single oven (strictly serial), and 54 minutes ($1 - s = 90\%$) to chop vegetables (perfectly parallel). Even if you hire 10,000 sous-chefs ($p \to \infty$) who chop the vegetables in 0.3 seconds, the banquet still takes **at least 6 minutes** ($S(\infty) = 1 / 0.10 = 10\times$ max speedup).
* **Gustafson's Law (Fixed-Time Task / Weak Scaling):** Nobody hires 1,000 sous-chefs to make a 4-person dinner in 6 minutes! You hire 1,000 sous-chefs to cook for a **4,000-person wedding in the same 1 hour**. Unlocking the kitchen still takes 6 minutes, and all 1,000 chefs chop for 54 minutes, producing $900.1\times$ the food in 1 hour!
* **Karp-Flatt Metric ($e(p)$):** A detective formula that takes your measured speedups at $p = 8, 16, 32, 64$ and calculates the "effective serial fraction." If $e(p)$ stays flat at $0.012$, you have a true Amdahl serial bottleneck (like a slow data loader). If $e(p)$ *creeps up* as $p$ increases ($0.011 \to 0.014 \to 0.017$), your problem isn't serial code—it's **network communication or stragglers growing with $p$**!
* **The ML Twist (Critical Batch Size $B_{\text{crit}}$):** In physics simulations, weak scaling (bigger grid) always gives proportionally more science. In Deep Learning, weak scaling means **increasing the global batch size $B = p \cdot t$**. Averaging 1,000,000 gradients in one step gives a super-accurate step direction, *but* past a critical batch size $B_{\text{crit}}$, those 1,000,000 samples are redundant—you get the exact same loss reduction as a batch of 64,000! Your hardware throughput ($\text{tokens/s}$) scales linearly, while your actual **time-to-train stalls completely**.

## 4. Visual Representation
```text
   AMDAHL (FIXED WORK) VS GUSTAFSON (SCALED)
   p=1:  [ Serial s ][---- Parallel 1-s ----]
   p=4:  [ Serial s ][Par/4]  <- Amdahl (Strong)
   p=4:  [ Serial s ][---- Parallel x 4 ----]
                              <- Gustafson (Weak)

   SPEEDUP CURVES: AMDAHL vs USL (RETROGRADE)
   S(p)
    60 +                                  .
       |         Gustafson (Linear)     .
    40 +       /                      .
       |     /   Amdahl (Asymptote 1/s)
    20 +   /   .----------------------
       | /   .      \
     0 +----+--------\------------------> p
       1   32   p*   128              512
                 ^
                 +-- USL / Overhead Peak p*
                     (Beyond p*, run is SLOWER!)
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS & Parallel Sysplex (USL Coherency $\kappa$):**
  * **Amdahl's Serial Fraction ($s$)** is the sequential **JES2 job initiation / allocation phase** or a single-threaded **ENQ (Enqueue) lock** on a catalog dataset.
  * **Gunther's Universal Scalability Law (USL)** ($C(p) = \frac{p}{1 + \sigma(p-1) + \kappa p(p-1)}$) was literally formulated to model enterprise SMP and **z/OS Parallel Sysplex Coupling Facility (CF)** scaling! Contention $\sigma$ is waiting for a shared CICS queue; Coherency $\kappa p(p-1)$ is the pairwise **XI (Cross-Invalidation) cache-coherency signaling** across Sysplex nodes when updating shared Db2 GBP (Group Buffer Pool) pages. Past $p^* = \sqrt{(1-\sigma)/\kappa}$, Sysplex throughput *drops* due to CF lock thrashing.
* **Enterprise Java & Database Connection Pools:**
  * Increasing microservice pods ($p$) against a single PostgreSQL primary exhibits USL retrograde scaling when lock contention and MVCC snapshot synchronization ($\kappa$) overwhelm actual query execution.

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 Speedup, Efficiency & Cloud Cost Interpretation
$$S(p) = \frac{T(1)}{T(p)}, \qquad E(p) = \frac{S(p)}{p} = \frac{T(1)}{p \cdot T(p)}$$
* **When $T(1)$ Does Not Fit in Memory:** Use the smallest feasible worker count $p_0$ as baseline:
$$S(p) = \frac{T(p_0)}{T(p)}, \qquad E(p) = \frac{p_0 \, T(p_0)}{p \, T(p)}$$
* **Financial Meaning:** $p \cdot T(p)$ is total **GPU-hours billed**. Efficiency $E(p)$ is the exact fraction of your cloud invoice that performed useful work.

### 6.2 Step-by-Step Derivation: Amdahl's Law (1967)
1. Normalize single-worker time $T(1) = 1$. Let $s \in [0, 1]$ be the strictly serial fraction and $(1 - s)$ be the perfectly parallelizable fraction.
2. On $p$ workers, the serial part still takes $s$, while the parallel part takes $\frac{1-s}{p}$:
$$T(p) = T(1)\left(s + \frac{1 - s}{p}\right)$$
3. Speedup $S(p)$ and Asymptotic Limit:
$$S(p) = \frac{T(1)}{T(p)} = \frac{1}{s + \frac{1 - s}{p}} \xrightarrow{p \to \infty} \frac{1}{s}$$
4. **50% Efficiency Rule:** For $E(p) = \frac{1}{p s + (1-s)} \ge 0.5$, we require $p s \le 1 \implies s \le \frac{1}{p}$. For $p = 512$ GPUs, your serial fraction must be **$s \le 0.2\%$**!

| Serial Fraction $s$ | $S(8)$ | $S(64)$ | $S(512)$ | Max Limit $1/s$ | Efficiency $E(512)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$5\%$** | $5.9\times$ | $15.4\times$ | $19.3\times$ | $20\times$ | $3.8\%$ |
| **$1\%$** | $7.5\times$ | $39.3\times$ | $83.8\times$ | $100\times$ | $16.4\%$ |
| **$0.1\%$** | $7.9\times$ | $60.2\times$ | $339\times$ | $1000\times$ | $66.2\%$ |

> **Solving the Opening 512-GPU Mystery:** Scaling from $p_0 = 8$ GPUs ($1\text{ node}$) to $p = 512$ GPUs ($64\times$ hardware) yielded only $19\times$ speedup. Plugging $p_{\text{rel}} = 64$ and $S = 19$ into Amdahl gives $s = \frac{1/19 - 1/64}{1 - 1/64} \approx 3.8\%$ of the 8-GPU step time ($\sim 2\text{ s}$ out of a $55\text{ s}$ step) that failed to shrink!

### 6.3 Step-by-Step Derivation: Amdahl with Growing Overheads & Optimal $p^*$
Augment $T(p)$ with a communication/synchronization overhead $c(p)$:
$$T(p) = T_1\left[s + \frac{1-s}{p}\right] + c(p)$$
* **Case 1 — Tree-Collective Overhead ($c(p) = c \log_2 p = \frac{c}{\ln 2}\ln p$):**
  Differentiate $T(p)$ with respect to $p$ and set to zero to find the minimum step time:
$$\frac{dT}{dp} = -\frac{T_1(1-s)}{p^2} + \frac{c}{p \ln 2} = 0 \implies p^* = \frac{T_1(1-s)\ln 2}{c}$$
  * *Worked Example:* $T_1 = 100\text{ s}, s = 0.01, c = 0.5\text{ s/doubling} \implies p^* = \frac{100 \times 0.99 \times 0.693}{0.5} \approx 137\text{ workers}$.
* **Case 2 — Linear / Ring Latency Overhead ($c(p) = c \cdot p$):**
$$\frac{dT}{dp} = -\frac{T_1(1-s)}{p^2} + c = 0 \implies p^* = \sqrt{\frac{T_1(1-s)}{c}}$$
  * *Worked Example:* $T_1 = 100\text{ s}, s = 0.01, c = 0.01\text{ s/worker} \implies p^* = \sqrt{\frac{100 \times 0.99}{0.01}} \approx 99\text{ workers}$.

### 6.4 Step-by-Step Derivation: Gustafson's Law (1988)
1. Fix the runtime on $p$ workers to $T(p) = 1$. Let $s$ be the fraction of runtime spent in serial code on the $p$-worker system, and $(1-s)$ be the fraction spent in parallel code.
2. To execute that same scaled workload on a **single worker**, the serial part still takes $s$, while the $p$ parallel parts take $p(1-s)$:
$$T_{\text{scaled}}(1) = s + p(1 - s)$$
3. **Scaled Speedup $S_G(p)$:**
$$S_G(p) = \frac{T_{\text{scaled}}(1)}{T(p)} = s + p(1 - s) = p - s(p - 1)$$
   * For $s = 5\%$: $S_G(64) = 64 - 0.05(63) = 60.85\times$, and $S_G(512) = 512 - 0.05(511) = 486.45\times$.

### 6.5 The Karp-Flatt Metric (1990) & Universal Scalability Law (USL)
* **Karp-Flatt Experimentally Determined Serial Fraction $e(p)$:**
  Rearranging Amdahl's equation $S(p) = \frac{1}{e + (1-e)/p}$ to solve for $e$:
$$e(p) = \frac{\frac{1}{S(p)} - \frac{1}{p}}{1 - \frac{1}{p}}$$

| Workers $p$ | Measured $S(p)$ | Efficiency $E(p)$ | Karp-Flatt $e(p)$ | Diagnostic Meaning |
| :---: | :---: | :---: | :---: | :--- |
| **8** | $7.4$ | $92.5\%$ | $0.0116$ | Baseline serial + comm fraction |
| **16** | $13.2$ | $82.5\%$ | $0.0141$ | $e(p)$ rising $\implies$ overhead growing with $p$ |
| **32** | $21.6$ | $67.5\%$ | $0.0155$ | Continues rising (network/stragglers) |
| **64** | $31.0$ | $48.4\%$ | $0.0169$ | Nearly $50\%$ efficiency lost to scaling overhead |

* **Universal Scalability Law (Gunther, 2007):**
$$C(p) = \frac{p}{1 + \sigma(p - 1) + \kappa \, p(p - 1)}, \qquad p^* = \sqrt{\frac{1 - \sigma}{\kappa}}$$
  where $\sigma$ is **contention** (serialisation) and $\kappa$ is **coherency** (pairwise exchange cost $\propto p^2$).

### 6.6 Statistical Efficiency, Gradient Noise Scale & Critical Batch Size ($B_{\text{crit}}$)
In Deep Learning weak scaling, global batch $B = p \cdot t$ grows with $p$. By McCandlish et al. (2018), given per-example gradient covariance $\Sigma$ and true gradient $G$:
$$B_{\text{noise}} = \frac{\text{tr}(\Sigma)}{\|G\|^2}, \qquad \left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1, \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}} \approx B_{\text{noise}}$$
where $S$ is optimization steps to reach target loss ($S_{\min}$ is steps at $B \to \infty$) and $E = B \cdot S$ is total training examples processed ($E_{\min}$ is data at $B \to 0$):
$$S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right)$$
* **$B \ll B_{\text{crit}}$:** Doubling $B$ halves steps $S$ (Linear LR scaling rule + warmup works; $E \approx E_{\min}$).
* **$B = B_{\text{crit}}$:** Requires $2 S_{\min}$ steps and $2 E_{\min}$ data examples ($50\%$ statistical efficiency).
* **$B \gg B_{\text{crit}}$ ("Statistical Amdahl"):** $S \to S_{\min}$ (extra data-parallel GPUs increase hardware $\text{tokens/s}$ but reduce steps $S$ by $\approx 0\%$, wasting compute!). Must switch to **Model Parallelism (TP/PP/SP/EP)** to scale further.

## 7. Practical Code / Syntax Vignette
```python
import numpy as np


def analyze_scaling_metrics(p_arr, s_measured):
  """Computes Efficiency, Karp-Flatt e(p), and fits Gunther's USL parameters (sigma, kappa)."""
  p = np.asarray(p_arr, dtype=np.float64)
  S = np.asarray(s_measured, dtype=np.float64)
  E = S / p
  # Karp-Flatt metric e(p)
  e_kf = (1.0 / S - 1.0 / p) / (1.0 - 1.0 / p)

  print(f"{'p':>5} | {'S(p)':>8} | {'E(p)':>8} | {'Karp-Flatt e(p)':>15}")
  print("-" * 46)
  for pi, si, ei, eki in zip(p, S, E, e_kf):
    print(f"{int(pi):5d} | {si:8.2f} | {ei*100:7.1f}% | {eki:15.4f}")

  # Fit USL: p/S(p) - 1 = sigma*(p - 1) + kappa*p*(p - 1)
  y = (p / S) - 1.0
  X = np.column_stack([p - 1.0, p * (p - 1.0)])
  (sigma, kappa), _, _, _ = np.linalg.lstsq(X, y, rcond=None)
  p_star = np.sqrt((1.0 - sigma) / kappa) if kappa > 0 else np.inf
  print(
      f"\nUSL Fit -> Contention sigma={sigma:.5f}, Coherency kappa={kappa:.6f}"
      f" => Optimal p*={p_star:.1f}"
  )


if __name__ == "__main__":
  # Slide 55 data
  analyze_scaling_metrics([8, 16, 32, 64], [7.4, 13.2, 21.6, 31.0])
```

## 8. Pitfalls & Gotchas
1. **"Gustafson Proves Amdahl Wrong" Fallacy:** Neither law is wrong; they answer orthogonal questions (fixed problem size $B$ vs. fixed per-worker load $t = B/p$). Furthermore, $s$ in Amdahl is a fraction of $T(1)$, whereas $s$ in Gustafson is a fraction of $T(p)$.
2. **Treating Replicated DDP Work as Parallel:** Under standard DDP (without ZeRO-1/FSDP), every rank executes the full Adam optimizer step on all $N$ parameters. In Amdahl's model, replicated work that does not shrink with $p$ is **serial work ($s$)**! Sharding the optimizer via **ZeRO-1** turns that $O(N)$ serial term into an $O(N/p)$ parallel term.
3. **Celebrating Weak-Scaling Throughput Past $B_{\text{crit}}$:** Reporting $95\%$ weak-scaling throughput efficiency at $1,024$ GPUs while hiding that the global batch grew $64\times$ beyond $B_{\text{crit}}$ (causing validation perplexity per wall-clock hour to degrade) is a classic HPC anti-pattern.

## 9. HPC Scorecard
* **Importance: 9/10** — Essential for capacity planning, diagnosing serial vs. communication bottlenecks via Karp-Flatt, and understanding the hardware-vs-statistical efficiency boundary ($B_{\text{crit}}$).
* **Difficulty: 7/10** — The calculus for optimal $p^*$ and USL regression are straightforward, but distinguishing Amdahl's $s$ from Gustafson's $s$ and McCandlish's noise scale trips up many practitioners.

---

# Topic 4: Strong vs. Weak Scaling, The $\alpha-\beta$ Collective Model, Topology & Stragglers

## 2. Add Anything Important Covered in TA Session Transcripts
* **Physical Data Center Infrastructure & Evolution of Scale (Sushant & Dr. Mandar Gurav):**
  * **Three Pillars of an HPC/AI Data Center:**
    1. **Compute Nodes:** Dual-socket CPU hosts (or Grace-Blackwell superchips) with 4 or 8 GPUs interconnected via intra-node **NVLink / NVSwitch** ($\sim 450\text{ GB/s}$ per GPU on H100).
    2. **Backend Fabric (East-West Compute Network):** Separate from the front-end management/login network. Uses **InfiniBand (IB)** or **RoCEv2 (RDMA over Converged Ethernet)** enabling **GPUDirect RDMA** (one GPU's NIC reads/writes another node's GPU HBM directly without bouncing through host CPU DRAM or OS kernel TCP/IP stacks). Network speeds evolved from $10 \to 25 \to 100 \to 200 \to 400\text{ Gbps}$ ($50\text{ GB/s}$) and $800\text{ Gbps}$ per port.
    3. **High-Speed Parallel Storage:** Distributed NVMe/flash fabrics (Lustre, GPFS/Spectrum Scale, WEKA) so checkpoint writes and dataset reads don't bottleneck on local disks.
  * **Form-Factor Evolution (Core $\to$ Server $\to$ Rack $\to$ Container):**
    * *Multi-core CPUs* $\to$ *8-GPU HGX/DGX Server Nodes* $\to$ *Rack-Scale NVLink Domains* (**NVIDIA GB200 NVL72** / **Vera Rubin** / **AMD Helios** where 72 GPUs across multiple compute trays share a single liquid-cooled NVLink switch backplane inside one rack) $\to$ *Data-Center Container Pods* (**DGX SuperPOD** scaling from 4 SU / 128 nodes / 1,024 GPUs up to 56+ SUs).
* **MPI Fundamentals, Process Binding & `mpiP` Profiling (Session 19):**
  * Always compile with wrapper compilers (`mpicc -O2 -g`) and check the underlying compiler via `mpicc -show`.
  * **Core Pinning & Hyperthreading:** Use `mpirun -np 4 --bind-to core --report-bindings ./app` to pin MPI ranks to physical CPU cores (`socket 0[core 0]`) so OS thread migration and hyperthreading context switches don't inject jitter into collective timings.
  * **Measuring Multi-Node Step Times with `MPI_Wtime()`:** Because ranks finish at slightly different times, measure local step duration `dt = MPI_Wtime() - t0` after an `MPI_Barrier`, and then call `MPI_Reduce(&dt, &dt_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD)`—the difference between `dt_max` and `dt_min` across ranks immediately quantifies **straggler/load-imbalance idle time**!

## 3. Intuitive Core Concept (Layman Breakdown)
* **The $\alpha-\beta$ Communication Model ($T = \alpha + n/\beta$):** Sending data over a network is like shipping packages by freight train:
  * **$\alpha$ (Latency):** The fixed $10\ \mu\text{s}$ paperwork and train-coupling delay before the first byte moves, no matter how small the box is.
  * **$\beta$ (Bandwidth):** How many megabytes per second flow once the train is moving.
  * **Half-Performance Size ($n_{1/2} = \alpha \beta$):** If $\alpha = 10\ \mu\text{s}$ and $\beta = 50\text{ GB/s}$, then $n_{1/2} = 500\text{ KB}$. If you send a $500\text{ KB}$ message, half your time is spent on paperwork ($\alpha$) and half on moving bytes ($n/\beta$); you only get **50% of the network's bandwidth**! Sending 300 tiny layer gradients one-by-one is like dispatching 300 separate freight trains each carrying a single envelope.
* **The Node Boundary Kink ($8 \to 16$ GPUs):** Inside a single 8-GPU node, GPUs talk over a 16-lane superhighway (**NVLink**, $450\text{ GB/s}$). The moment you scale from 8 GPUs (1 node) to 16 GPUs (2 nodes), data must exit through the building's loading dock (**InfiniBand/RoCE NIC**, $50\text{ GB/s}$)—a **$9\times$ bandwidth drop**! That is why every honest scaling plot has a sharp downward kink between $p=8$ and $p=16$.
* **Stragglers:** In synchronous training, 1,024 GPUs lock arms at every step. Even if every GPU is healthy with a tiny $2\%$ random speed fluctuation, waiting for the **slowest of 1,024 random variables** ($\mu + \sigma\sqrt{2\ln p}$) automatically makes the entire cluster **$7.4\%$ slower**!

## 4. Visual Representation
```text
   THE NODE BOUNDARY (HIERARCHICAL ALL-REDUCE)
   +-----------------------------------------+
   | Node 0 (8x H100)                        |
   | [GPU0..7] <== NVLink (450 GB/s) ==>     |
   |     |  1. Intra-node Reduce-Scatter     |
   +-----+-----------------------------------+
         |
         |  2. Inter-node All-Reduce (1/8th)
         |     over IB/RoCE NIC (50 GB/s)
         v
   +-----+-----------------------------------+
   | Node 1 (8x H100)                        |
   | [GPU0..7] <== NVLink (450 GB/s) ==>     |
   |        3. Intra-node All-Gather         |
   +-----------------------------------------+

   EFFECTIVE BANDWIDTH vs MESSAGE SIZE (n_1/2)
   BW (GB/s)
    50 +                          .----------
       |                       .
    25 + - - - - - - - - - - * (n_1/2 = 500KB)
       |                   . :
     0 +=================----+---------------
      1KB   10KB  100KB 500KB 1MB  10MB  1GB
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS Sysplex & DASD I/O:**
  * **$\alpha-\beta$ Model & $n_{1/2}$:** Maps directly to **DASD / FICON I/O Service Time** = `PEND + DISC` (protocol/seek latency $\alpha$) + `CONN` (data transfer time $n/\beta$). Performing 1,000 unbuffered single-record VSAM reads is latency-bound; setting `BUFND=32` or block-level sequential prefetching aggregates reads above $n_{1/2}$ (exactly like DDP gradient bucketing).
  * **The Node Boundary ($8 \to 16$ GPUs):** Identical to scaling a CICS/Db2 workload from **Single-CEC LPARs communicating via HiperSockets / Shared Memory** ($\sim\text{hundreds of GB/s}$) across **two physical Mainframe CECs over External Coupling Links (ICL / InfiniBand)** ($\sim 10\times$ lower bandwidth, higher latency).
* **Enterprise Java & Distributed Systems:**
  * **Stragglers ($\mathbb{E}[\max T_i] \approx \mu + \sigma\sqrt{2\ln p}$):** This is the **Tail-At-Scale / Fan-Out Latency problem** (Jeff Dean, Google): if a fan-out search query waits for 1,000 shard servers whose response times are $\mathcal{N}(\mu, \sigma^2)$, the p99.9 tail of a single shard dictates overall transaction latency (e.g., one JVM experiencing a minor Young-Gen GC pause stalls all 1,000 workers).

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 Strong vs. Weak Scaling in Deep Learning
| Dimension | Strong Scaling (Amdahl Regime) | Weak Scaling (Gustafson Regime) |
| :--- | :--- | :--- |
| **Fixed Quantity** | Total global batch $B$ is fixed; per-GPU tokens $t = B/p$ shrink as $1/p$. | Per-GPU tokens $t$ are fixed; global batch $B = p \cdot t$ grows linearly with $p$. |
| **Efficiency Formula** | $E_{\text{strong}}(p) = \frac{p_0 \, T(p_0)}{p \, T(p)}$ (Ideal: $T \propto 1/p$, slope $-1$ on log-log) | $E_{\text{weak}}(p) = \frac{T(p_0)}{T(p)}$ (Ideal: $T = \text{const}$, flat horizontal line) |
| **Roofline & Network Impact** | As $t = B/p$ shrinks, GEMM intensity $I \approx t$ slides down the HBM roofline, and $I_{\text{net}} = 1.5t$ falls below the network ridge! | GEMM intensity $I$ and comm intensity $I_{\text{net}} = 1.5t$ stay constant; only node-boundary drop and latency $\alpha(p)$ hurt. |
| **Primary Failure Mode** | Exposed communication ($T_{\text{comm}}/T_{\text{comp}} \propto p$) and launch overheads dominate. | Exceeding Critical Batch Size ($B > B_{\text{crit}}$) wastes compute statistically. |

### 6.2 Hockney's $\alpha-\beta$ Model & Collective Communication Costs
For a point-to-point message of $n$ bytes with startup latency $\alpha$ ($\text{s}$) and link bandwidth $\beta$ ($\text{bytes/s}$):
$$T_{\text{msg}}(n) = \alpha + \frac{n}{\beta}, \qquad \beta_{\text{eff}}(n) = \frac{n}{\alpha + n/\beta} = \frac{\beta}{1 + \frac{\alpha\beta}{n}}, \qquad n_{1/2} = \alpha \beta$$
For $p$ ranks with $n$ bytes per rank (ignoring local reduction arithmetic):

| Collective Operation (Algorithm) | Time Complexity $T(p, n)$ | Primary Deep Learning Use Case |
| :--- | :--- | :--- |
| **Broadcast** (Binomial Tree) | $\lceil \log_2 p \rceil \left(\alpha + \frac{n}{\beta}\right)$ | Initial weight sync, rank-0 broadcasts |
| **Reduce-Scatter (RS)** (Ring) | $(p - 1)\alpha + \frac{p - 1}{p}\frac{n}{\beta}$ | ZeRO-2 / ZeRO-3 / FSDP gradient reduction, TP/SP |
| **All-Gather (AG)** (Ring) | $(p - 1)\alpha + \frac{p - 1}{p}\frac{n}{\beta}$ | FSDP parameter gathering, Tensor Parallelism |
| **All-Reduce** ($\text{Ring} = \text{RS} + \text{AG}$) | $2(p - 1)\alpha + 2\frac{p - 1}{p}\frac{n}{\beta}$ | DDP gradient averaging (bandwidth-optimal) |
| **All-Reduce** (Double Binary Tree) | $\approx 2 \log_2 p \, \alpha + 2\frac{n}{\beta}$ | Large $p$, small/medium $n$ (latency-optimal) |
| **All-to-All** (Pairwise Exchange) | $(p - 1)\alpha + \frac{p - 1}{p}\frac{n}{\beta}$ | MoE expert token routing, Sequence Parallelism |

> **`nccl-tests` Algorithmic vs. Bus Bandwidth:** If `all_reduce` of $n$ bytes takes time $t$, algorithmic bandwidth is $\text{algbw} = n/t$. Because Ring All-Reduce physically transfers $2\frac{p-1}{p}n$ bytes per GPU, the hardware **bus bandwidth** (which you plug into $\beta_{\text{net}}$) is:
$$\text{busbw} = \text{algbw} \times 2\frac{p - 1}{p}$$

### 6.3 Analytical Data-Parallel Scaling Model & 7B Worked Example
With $t$ tokens/GPU, $N$ parameters, $G = 2N$ gradient bytes (BF16), $n_b$ buckets, achieved GEMM throughput $\pi_{\text{eff}}$, and overlap fraction $\eta \in [0, 1]$:
$$T(p) = \underbrace{\frac{6 N t}{\pi_{\text{eff}}}}_{T_{\text{comp}}} + (1 - \eta)\underbrace{\left[2(p - 1)\alpha_b n_b + 2\frac{p - 1}{p}\frac{G}{\beta}\right]}_{T_{\text{comm}}} + T_{\text{fixed}}$$
* **Worked Strong-Scaling Table for 7B Model ($N = 7\text{B}, G = 14\text{ GB}, B = 4.19\text{M tokens}, \pi_{\text{eff}} = 400\text{ TF}$):**
  * Intra-node ($p = 8$): $\beta = 450\text{ GB/s}$ (NVLink). Inter-node ($p \ge 64$): $\beta = 50\text{ GB/s}$.
  * $T_{\text{comp}} = t \cdot \frac{6 \times 7 \times 10^9}{400 \times 10^{12}} = t \times 1.05 \times 10^{-4}\text{ s}$.

| GPUs $p$ | Tokens/GPU $t = B/p$ | $T_{\text{comp}}$ (s) | $T_{\text{comm}}$ (s) | $T_{\text{step}}$ ($\eta=0$, No Overlap) | $E_{\text{strong}}$ ($\eta=0$) | $E_{\text{strong}}$ ($\eta=1$, Perfect Overlap) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** (1 node) | $524,288$ | $55.05$ | $0.05$ | $55.10$ | $100\%$ | $100\%$ |
| **64** (8 nodes) | $65,536$ | $6.88$ | $0.55$ | $7.43$ | $93\%$ | $100\%$ |
| **512** (64 nodes) | $8,192$ | $0.86$ | $0.56$ | $1.42$ | $61\%$ | $100\%$ |
| **1024** (128 nodes) | $4,096$ | $0.43$ | $0.56$ | $0.99$ | $43\%$ | **$77\%$** ($T_{\text{comm}} > T_{\text{comp}}$!) |

> **Critical Observation at $p = 1024$:** At $t = 4,096\text{ tokens/GPU}$, we dropped below the $5,300$-token network ridge for a $50\text{ GB/s}$ fabric ($T_{\text{comm}} = 0.56\text{ s} > T_{\text{comp}} = 0.43\text{ s}$). Even **100% perfect overlap** ($\eta = 1$) caps efficiency at $\frac{0.43}{0.56} \approx 77\%$!

### 6.4 Straggler Statistics & Isoefficiency Function
* **Expected Maximum of $p$ i.i.d. Gaussian Step Times $T_i \sim \mathcal{N}(\mu, \sigma^2)$:**
$$\mathbb{E}\left[\max_{1 \le i \le p} T_i\right] \approx \mu + \sigma\sqrt{2 \ln p}$$
  For $\sigma = 0.02\mu$ ($2\%$ jitter): slowdown is $4.1\%$ at $p=8$, $5.8\%$ at $p=64$, $7.4\%$ at $p=1024$, and $8.8\%$ at $p=16,384$ (and much worse under real fat-tailed thermal/network stragglers).
* **Isoefficiency Function (Grama, Gupta & Kumar, 1993):**
  Define total overhead across all workers as $T_o(W, p) = p \cdot T(p) - W$. Then $E = \frac{1}{1 + T_o(W, p)/W}$. To keep efficiency $E$ constant as $p$ grows, total work $W = 6NB$ must grow at least as fast as $T_o(W, p)$:
$$W = K \cdot T_o(W, p), \qquad K = \frac{E}{1 - E}$$
  * *Bandwidth term of Ring All-Reduce:* $T_o \approx p \cdot \frac{2G}{\beta} \implies W \propto p \implies B \propto p$ (constant tokens/GPU $t$, i.e., standard weak scaling!).
  * *Latency term of Ring All-Reduce:* $T_o \approx p \cdot 2(p-1)\alpha \implies W \propto p^2$ (requires $B \propto p^2$ unless switched to a Tree All-Reduce where $T_o \propto p \log_2 p$).

## 7. Practical Code / Syntax Vignette
```c
/* mpi_scaling_timer.c: Measures step time & straggler imbalance via MPI_Wtime */
#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int warmup = 2, steps = 5;
    float grad_buf[1024];
    for (int i = 0; i < 1024; ++i) grad_buf[i] = (float)rank;

    for (int s = 0; s < warmup + steps; ++s) {
        MPI_Barrier(MPI_COMM_WORLD); /* Synchronize all ranks before timing */
        double t0 = MPI_Wtime();

        /* Simulated compute + blocking All-Reduce */
        MPI_Allreduce(MPI_IN_PLACE, grad_buf, 1024, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

        double dt_local = MPI_Wtime() - t0;
        double dt_min, dt_max, dt_sum;
        MPI_Reduce(&dt_local, &dt_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&dt_local, &dt_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&dt_local, &dt_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0 && s >= warmup) {
            printf("Step %d | Mean: %.6fs | Min: %.6fs | Max (Step Time): %.6fs | Straggler Gap: %.6fs\n",
                   s - warmup, dt_sum / size, dt_min, dt_max, dt_max - dt_min);
        }
    }
    MPI_Finalize();
    return 0;
}
```
```bash
# Cluster Network Verification (nccl-tests) & Strong Scaling Sweep
./build/all_reduce_perf -b 8 -e 8G -f 2 -g 8                        # Intra-node NVLink check
srun -N 4 --ntasks-per-node=8 ./build/all_reduce_perf -b 1M -e 4G -f 2 -g 1  # Multi-node IB check
```

## 8. Pitfalls & Gotchas
1. **Omit the Node-Boundary Point ($p=8 \to 16$) in Scaling Plots:** One of Bailey's *"Twelve Ways to Fool the Masses"*. Omitting the transition from intra-node NVLink ($450\text{ GB/s}$) to inter-node InfiniBand ($50\text{ GB/s}$) hides the $10\times$ bandwidth cliff.
2. **Plugging Algorithmic Bandwidth (`algbw`) Instead of Bus Bandwidth (`busbw`) into $\alpha-\beta$ Models:** `algbw` divides tensor size $G$ by time $T$, ignoring the $2\frac{p-1}{p}$ ring multiplier. Always use `busbw` from `nccl-tests` as $\beta$.
3. **Putting Tensor Parallelism (TP) Across Nodes:** Because TP performs two blocking `all-reduce` (or `reduce-scatter` + `all-gather`) collectives *per transformer layer* on the critical path, running TP across $50\text{ GB/s}$ inter-node links instead of $450\text{ GB/s}$ intra-node NVLink destroys MFU. Always keep TP inside the node (or NVL72 rack) and put DP/PP across nodes.

## 9. HPC Scorecard
* **Importance: 10/10** — Predicts multi-node performance before spending $100,000+ on cluster rental.
* **Difficulty: 8/10** — Combining $\alpha-\beta$ ring/tree latency-bandwidth costs, hierarchical topology drops, and isoefficiency derivations requires solid quantitative rigor.

---

# Topic 5: Communication-Computation Overlap (DDP, FSDP, TP/PP/MoE & Resource Contention)

## 2. Add Anything Important Covered in TA Session Transcripts
* **Why Standard MPI Collectives Cannot Match NCCL on NVSwitch Topologies (Dr. Mandar Gurav):**
  * In modern NVIDIA nodes (HGX H100, GB200), GPUs connect to multiple **NVSwitch chips** forming a non-blocking all-to-all fat-tree inside the node, paired with multiple $400\text{ Gb/s}$ ConnectX-7 NICs and BlueField DPUs.
  * Standard CPU-centric MPI implementations do not automatically exploit multi-rail NVLink Switch trees, in-network reductions (**SHARP / NVLS**), or GPU stream-ordered DMA engines. **NCCL (NVIDIA Collective Communication Library)** (and **RCCL** on AMD) launches specialized GPU kernels on dedicated CUDA streams that are topology-aware, automatically selecting Ring vs. Double-Binary Tree vs. NVLS algorithms based on message size and fabric topology.
* **Debugging Silent MPI/NCCL Hangs & Mismatched Collectives (Session 19):**
  * When a distributed job prints nothing and hangs indefinitely, the #1 culprit is **data-dependent control flow causing one rank to skip a collective** or call buckets in a different order.
  * Always set `export TORCH_NCCL_ASYNC_ERROR_HANDLING=1` so timed-out ranks abort immediately with a stack trace rather than burning GPU hours in an infinite spin-wait.

## 3. Intuitive Core Concept (Layman Breakdown)
Imagine a 6-floor accounting firm (a 6-layer neural network) closing the books at the end of the day (**Backward Pass**).
* **Why Backward Order Enables Overlap:** Because of the calculus chain rule, backpropagation starts at the top floor (**Layer 6**) and works down to the ground floor (**Layer 1**). As soon as Floor 6 finishes its numbers (gradients), those numbers never change again during this step!
* **DDP Bucketing & Overlap:** Instead of waiting for Floors 6, 5, 4, 3, 2, and 1 to *all* finish before calling the courier (**Serial All-Reduce**), the courier packs Floor 6 and Floor 5 into **Bucket 1** and starts driving it across town **while the accountants are still calculating Floors 4, 3, 2, and 1**!
* **The Bucket-Size Goldilocks Dilemma (`bucket_cap_mb`):**
  * *Buckets too tiny (1 KB):* The courier leaves immediately, but sends 10,000 separate bicycles, paying startup latency $\alpha$ every time (latency-bound below $n_{1/2}$).
  * *One giant bucket (14 GB):* Maximum freight efficiency, *but* the courier can't leave until Floor 1 finishes, so **0% of communication is overlapped**!
* **What Can NEVER Be Overlapped (The Tail):** Floor 1's gradients (**the final bucket**) aren't ready until the backward pass is 100% finished. Its courier trip is **always exposed**.
* **Why Overlap Isn't Free (Resource Contention):** The courier doesn't magically teleport packages—NCCL uses **GPU SMs (thread blocks)** and **HBM memory bandwidth** to read, sum, and write gradient chunks. While the courier is using 20 of your 132 SMs and saturating the loading dock, the accountants computing Floors 3 and 2 run **slower**!

## 4. Visual Representation
```text
   DDP REVERSE-ORDER BUCKETING & OVERLAP
   Layers:   [L1 | L2]   [L3 | L4]   [L5 | L6]
             Bucket 3    Bucket 2    Bucket 1
   Bwd Flow: <--------------------------------
             (L6 finishes 1st -> Bucket 1 1st)

   TIMELINE: SERIAL vs OVERLAPPED
   Serial:
   Comp: [Fwd][----- Backward -----]          [Opt]
   Comm:                            [AllReduce]
   
   Overlapped (Buckets b1..b4):
   Comp: [Fwd][----- Backward -----]    [Opt]
   Comm:         [b1][b2][b3][b4]
                             ^^^^
                             Exposed Tail!

   FSDP / ZERO-3 LAYER PIPELINING (FORWARD)
   Compute Stream: [  Fwd L_i  ][ Fwd L_i+1 ]
   Comm Stream:    [AG L_i+1]   [AG L_i+2]
                   (Prefetch!)
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS Double-Buffering (`QSAM BUFNO`) & Channel Programs:**
  * **DDP Bucket Overlap** is identical to **z/OS QSAM Double/Multi-Buffering** and **Asynchronous Channel Subsystem (CSS) Execution**: while the CPU executes instructions on Buffer 1, the I/O Channel Processor concurrently drains Buffer 2 over FICON.
  * **The Bucket-Size Trade-off (`bucket_cap_mb = 25`)** maps directly to **DASD Block Size (`BLKSIZE`) Optimization** on z/OS: small `BLKSIZE` causes excessive Inter-Block Gaps (IBGs) and channel startup interrupts ($\alpha$); an excessively massive block delays first-byte processing and exhausts region memory.
  * **FSDP Parameter Prefetching (`forward_prefetch=True`)** is identical to **Db2 Sequential Prefetch (`SEQPREFETCH`)** staging the next cylinder of table pages into the buffer pool before the SQL cursor reaches them, paired with **Buffer Pool Page Stealing limits (`limit_all_gathers=True`)** so prefetched pages don't cause an `S878` Out-Of-Memory abend!
* **Enterprise Java:**
  * Calling `loss.item()` mid-step is like calling `CompletableFuture.join()` inside the loop that dispatches async HTTP requests—it forces synchronous serialization and destroys pipeline overlap.

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 The Mathematical Overlap Model & Three Levers
$$T_{\text{step}} = T_{\text{comp}} + T_{\text{comm}} - T_{\text{overlap}} = T_{\text{comp}} + (1 - \eta) T_{\text{comm}}, \qquad \eta = \frac{T_{\text{overlap}}}{T_{\text{comm}}} \in [0, 1]$$
$$\max(T_{\text{comp}}, T_{\text{comm}}) \le T_{\text{step}} \le T_{\text{comp}} + T_{\text{comm}}$$
* **Structural Limit on $\eta$:** Gradient communication can only overlap with independent backward computation ($\approx \frac{2}{3}$ of total compute FLOPs), because step $k+1$'s forward pass depends on updated weights from step $k$.
* **The Three Optimization Levers (In Strict Order):**
  1. **Hide It (Overlap):** Autograd bucketing, FSDP parameter prefetching, async TP/PP pipelining.
  2. **Shrink It (Reduce Bytes):** BF16 gradients ($2\times$ reduction vs FP32), gradient accumulation with `model.no_sync()`, PowerSGD low-rank compression.
  3. **Move It to Faster Links (Topology):** Keep TP intra-node on NVLink, hierarchical intra-node RS $\to$ inter-node AR $\to$ intra-node AG.

### 6.2 How PyTorch DDP Overlaps: Autograd Hooks & Buckets
1. At initialization, `DistributedDataParallel` groups parameters into contiguous buffers (**buckets**, default `bucket_cap_mb=25`) in **reverse parameter registration order** ($L_{\text{last}} \to L_1$) matching backward execution order. (The very first bucket is sized at $1\text{ MB}$ so communication starts immediately).
2. During `loss.backward()`, C++ autograd hooks fire as each parameter's gradient finishes accumulating.
3. Once *all* parameters in Bucket $k$ are ready, DDP enqueues a non-blocking `ncclAllReduce` on a dedicated NCCL CUDA stream.
4. **Why Unused Parameters Hurt (`find_unused_parameters=True`):** All ranks **must** execute collectives on buckets in the exact same order, or they deadlock/corrupt gradients. If conditional branching skips a parameter, DDP must traverse the autograd graph every step to mark unused parameters ready early.
5. **What Cannot Be Overlapped:**
   * **The Tail:** The final bucket (containing $L_1$'s gradients) only finishes when `backward()` ends; its `all-reduce` is always exposed.
   * **Global Gradient-Norm Clipping (`clip_grad_norm_`):** Requires a global reduction of $\sum_i \|g_i\|_2^2$ across all parameters *after* all buckets finish reducing and *before* the optimizer can step.
   * **The Optimizer Step** (unless using fused *optimizer-in-backward* per-bucket updates).

### 6.3 Gradient Accumulation & `model.no_sync()`
When accumulating gradients over $k$ micro-batches before calling `optimizer.step()`:
* **Without `no_sync()`:** DDP triggers a full `all-reduce` at the end of *every* micro-batch ($k \times$ communication volume!).
* **With `no_sync()` on micro-batches $0 \dots k-2$:** Gradients accumulate locally in GPU HBM; `all-reduce` runs only on micro-batch $k-1$.
* **Effect on Network Roofline:** Compute per step increases $k\times$ while communication stays $1\times$, multiplying communication intensity by $k$:
$$I_{\text{net}} = 1.5 \cdot (k \cdot t_{\text{micro}}) \quad (\text{Cheapest way to climb above the network ridge } I_{\text{net}}^*!)$$
* **Trade-off:** Communication can now only overlap with the **last ($k$-th) micro-batch's backward pass** ($\frac{1}{k}$ of backward compute).

### 6.4 Overlap Across All Parallelism Dimensions (FSDP, TP, PP, MoE)
| Parallelism Mode | Collective / Communication Pattern | How Overlap Is Achieved |
| :--- | :--- | :--- |
| **DDP (Data)** | `All-Reduce` ($2N$ BF16 bytes) during backward | Reverse-order autograd buckets (`bucket_cap_mb`, `gradient_as_bucket_view=True`) |
| **FSDP / ZeRO-3** | `All-Gather` params in Fwd ($N$) + `All-Gather` params in Bwd ($N$) + `Reduce-Scatter` grads in Bwd ($N$) $\implies \mathbf{1.5\times}$ **DDP volume** ($6N$ vs $4N$ wire bytes) | **Prefetching:** `All-Gather` layer $i+1$ while computing layer $i$ (`forward_prefetch=True`, `backward_prefetch=BACKWARD_PRE`, rate-limited via `limit_all_gathers=True`) |
| **Tensor (TP)** | `All-Reduce` or `RS + AG` *inside every layer* on the critical path | Split GEMM input into chunks; pipeline chunk $k$'s collective with chunk $k+1$'s GEMM (`--tp-comm-overlap`) |
| **Pipeline (PP)** | Point-to-point `Send/Recv` of activations at stage boundaries | **1F1B** and **Interleaved 1F1B** schedules; async P2P on separate CUDA streams |
| **Expert (MoE)** | Two `All-to-All` token dispatches/combines per MoE layer | Overlap micro-batch $A$'s `All-to-All` with micro-batch $B$'s attention/MLP compute (e.g., **DeepSeek-V3 DualPipe**) |

> **Why FSDP Can Beat DDP Despite $1.5\times$ More Bytes:** (1) Every collective (`AG` and `RS`) is pipelined per-layer across both forward *and* backward passes (not just backward); (2) each rank only executes $1/p$ of the memory-bound optimizer step; (3) freeing sharded weights saves huge HBM capacity, allowing a **larger micro-batch $t$** which pushes GEMMs higher up the HBM and Network rooflines!

### 6.5 Resource Contention: Why Overlap Is Not Free
1. **SM Contention:** NCCL collectives execute as CUDA kernels that occupy GPU Streaming Multiprocessors (1 thread block per NCCL ring/tree channel). Those SMs are unavailable for GEMM thread blocks! (For example, **DeepSeek-V3** explicitly budgets **20 out of 132 SMs** on H800 exclusively for communication).
2. **HBM Bandwidth Contention:** NCCL reads and writes gradient buffers in HBM while GEMMs/LayerNorms concurrently stream activations from HBM, slowing down overlapped compute kernels.
3. **Result:** Overlapped step time can actually be *slower* than serial if communication slows down critical-path compute or fragments SM waves. Always verify with **Holistic Trace Analysis (`HTA`)** and wall-clock timers.

## 7. Practical Code / Syntax Vignette

### 7.1 Production DDP Tuning, `no_sync()` Accumulation & PowerSGD Compression
```python
from contextlib import nullcontext
import torch
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as dh, powerSGD_hook as ps
from torch.nn.parallel import DistributedDataParallel as DDP

# 1. Optimal DDP Initialization with Zero-Copy Bucket Views & Static Graph
model = DDP(
    raw_model.to(local_rank),
    device_ids=[local_rank],
    bucket_cap_mb=50,  # Tuned above n_1/2 without delaying first launch
    gradient_as_bucket_view=True,  # Avoids extra memcpy from param.grad into bucket
    static_graph=True,  # Skips per-step unused-parameter graph traversal
)

# 2. Optional Communication Volume Reduction: BF16 or PowerSGD Low-Rank Hook
model.register_comm_hook(state=None, hook=dh.bf16_compress_hook)
# Or low-rank PowerSGD (rank=2) with error feedback for slow 50 GB/s fabrics:
# power_state = ps.PowerSGDState(process_group=None, matrix_approximation_rank=2)
# model.register_comm_hook(state=power_state, hook=ps.powerSGD_hook)

# 3. Gradient Accumulation with no_sync() (k micro-batches per step)
for i, mb in enumerate(micro_batches):
  is_last_microbatch = i == len(micro_batches) - 1
  sync_ctx = nullcontext() if is_last_microbatch else model.no_sync()

  with sync_ctx:
    loss = loss_fn(model(mb.x), mb.y) / len(micro_batches)
    loss.backward()  # All-Reduce fires ONLY when is_last_microbatch is True!

optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

### 7.2 Measuring Exposed Communication with Holistic Trace Analysis (`HTA`) & Debugging NCCL
```python
from hta.trace_analysis import TraceAnalysis

# Analyze multi-rank Kineto JSON traces saved in ./traces
analyzer = TraceAnalysis(trace_dir="./traces")
temporal_df = analyzer.get_temporal_breakdown()  # Compute vs Non-Compute vs Idle %
overlap_df = analyzer.get_comm_comp_overlap()  # % of NCCL time overlapped with compute
idle_df = analyzer.get_idle_time_breakdown()  # Host-wait vs Kernel-wait vs Straggler
```
```bash
# Production NCCL Diagnostic Environment Variables
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1  # Fail fast on rank timeout instead of hanging
# Verify log prints "NET/IB" (InfiniBand) across nodes and "P2P/NVL" (NVLink) inside node.
# If log says "NET/Socket", NCCL silently fell back to host TCP/IP (10x slowdown!).
```

## 8. Pitfalls & Gotchas
1. **Forgetting `model.no_sync()` During Gradient Accumulation:** Causes DDP to run a full $2N$ `all-reduce` on every micro-batch, multiplying network traffic by $k\times$ for zero mathematical benefit.
2. **Silent TCP Socket Fallback (`NET/Socket`):** If InfiniBand drivers (`mlx5`) or container device mounts (`/dev/infiniband`) are misconfigured, NCCL silently falls back to standard Ethernet TCP sockets, slashing inter-node bandwidth by $10\times$ without raising an error unless you inspect `NCCL_DEBUG=INFO`.
3. **Unbounded FSDP Prefetching (`limit_all_gathers=False`):** If the CPU enqueues `All-Gather` collectives faster than the GPU executes forward layers, FSDP materializes all layers' full parameters simultaneously in HBM, causing an immediate CUDA Out-Of-Memory (OOM) crash.

## 9. HPC Scorecard
* **Importance: 10/10** — Hiding and shrinking communication is the core engineering discipline behind modern distributed frameworks (DDP, FSDP2, Megatron-LM, DeepSeek DualPipe).
* **Difficulty: 8/10** — Reasoning about asynchronous multi-stream dependencies, reverse-order autograd hooks, and SM/HBM contention between NCCL and GEMMs requires deep systems mastery.

---

# Topic 6: Putting It Together — End-to-End Diagnostic Playbook & Case Study

## 2. Add Anything Important Covered in TA Session Transcripts
* **Top-Down Diagnostic Discipline (Dr. Mandar Gurav & Prof. Olympus):**
  * Never jump straight to rewriting CUDA kernels or changing NCCL environment variables (`NCCL_ALGO=Ring` vs `Tree`—NCCL's internal cost tables are almost always better than manual overrides).
  * Follow the strict top-down funnel: **1. Macro Step Time & MFU ($6ND$)** $\to$ **2. Multi-Rank Timeline (`nsys` / `HTA`)** to eliminate GPU idle gaps and exposed communication $\to$ **3. Kernel Breakdown** to fuse memory-bound element-wise ops $\to$ **4. Single-GPU Roofline (`ncu`)** to fix GEMM arithmetic intensity and tile quantisation.

## 3. Intuitive Core Concept (Layman Breakdown)
Think of optimizing a distributed training job like an **Emergency Room Triage Flowchart**:
1. **Check the Patient's Pulse (Step Time & MFU):** Is MFU $< 20\%$? The patient is in shock.
2. **Stop the Bleeding (Idle Gaps in Timeline):** Is the GPU sitting completely idle waiting for CPU data loaders or blocked by `.item()` print statements? Fix the data pipeline and remove host syncs first—nothing else matters while the GPU is asleep!
3. **Clear the Airway (Exposed Communication $> 10\%$):** Are the GPUs waiting on each other after every backward pass? Turn on BF16 gradient reduction, FSDP prefetching, tuned buckets, and `no_sync()`.
4. **Fix Metabolic Drag (Memory-Bound Kernels):** Are LayerNorms and activations eating $25\%+$ of runtime? Apply `torch.compile` to fuse them in registers.
5. **Maximize Muscle Output (GEMMs Below Compute Roof):** Are GEMMs starved of tokens ($I < I^*$)? Increase the micro-batch size (using selective activation checkpointing to free HBM) so GEMMs climb onto the flat compute roof!

## 4. Visual Representation
```text
   MASTER DIAGNOSTIC TRIAGE FLOWCHART
   +-----------------------------------+
   | Measure T_step, MFU, Scaling E(p) |
   +-----------------+-----------------+
                     |
                     v
   +-----------------------------------+
   | 1. GPU Idle Gaps in Timeline?     |
   | -> Fix: Prefetch, Pinned Mem,     |
   |    Remove .item(), CUDA Graphs    |
   +-----------------+-----------------+
                     | No
                     v
   +-----------------------------------+
   | 2. Exposed Comm > 10% of Step?    |
   | -> Fix: Overlap, Buckets, no_sync,|
   |    BF16 Grads, Check nccl-tests   |
   +-----------------+-----------------+
                     | No
                     v
   +-----------------------------------+
   | 3. Memory-Bound Ops a Big Share?  |
   | -> Fix: torch.compile (Fusion),   |
   |    Fused Adam, FlashAttention     |
   +-----------------+-----------------+
                     | No
                     v
   +-----------------------------------+
   | 4. GEMMs Below Compute Roof?      |
   | -> Fix: Larger Micro-Batch,       |
   |    Dims x64, BF16/FP8, Less TP    |
   +-----------------+-----------------+
                     | No
                     v
   +-----------------------------------+
   | Near Physical Bounds!             |
   | -> Change Algorithm or Scale Out  |
   +-----------------------------------+
```

## 5. The Systems & Enterprise Analogy
* **Mainframe / z/OS WLM & RMF Post-Processor Triage:**
  * The 4-stage diagnostic flowchart is the exact methodology used by z/OS Systems Programmers reading an **RMF Monitor III Delay Report**:
    1. Eliminate `ENQ` / `HSM` / `OPER` delays (Idle gaps).
    2. Eliminate `CF` / `XCF` coupling link delays (Exposed communication).
    3. Eliminate `DASD` / Buffer Pool paging delays via in-memory chaining (Kernel fusion).
    4. Tune compiler `ARCH(14)` vector instructions and Db2 batching (GEMM Roofline).

## 6. Deep-Dive Mechanics & Mathematical Formulations

### 6.1 Case Study: Taking a 7B Model on 256 H100s (32 Nodes, FSDP) from 19% to 41% MFU
Every row applies **one single change** following the *Model $\to$ Measure $\to$ Locate $\to$ Fix* loop for a fixed training recipe:

| Iteration / Stage | Diagnostic Evidence from Tool | Single Engineering Change Applied | Measured $T_{\text{step}}$ (s) | Achieved MFU (%) | Step Speedup |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **0. Baseline** | Initial $6ND$ model vs. median timer | Unoptimized FSDP default run | $10.0\text{ s}$ | **$19\%$** | $1.00\times$ |
| **1. Data Pipeline** | **Timeline (`nsys`):** GPU stream sits idle at the start of every step | 8 DataLoader workers, `pin_memory=True`, async prefetch | $8.6\text{ s}$ | **$22\%$** | $1.16\times$ |
| **2. Communication** | **HTA:** Only $35\%$ comm overlap; gradients reduced in FP32 | Switch to BF16 grad reduce, enable FSDP prefetch, tune buckets | $6.9\text{ s}$ | **$28\%$** | $1.45\times$ |
| **3. Memory-Bound Ops** | **Kineto Kernel Breakdown:** Norms + activations consume $22\%$ of step time | Enable `torch.compile` (Inductor Triton kernel fusion) | $5.6\text{ s}$ | **$34\%$** | $1.79\times$ |
| **4. GEMM Roofline** | **Roofline (`ncu`):** GEMMs sit on slope at $I \approx 60$ (micro-batch $= 1$) | Increase micro-batch to $4$ via selective activation checkpointing | $4.6\text{ s}$ | **$41\%$** | **$2.17\times$** |

### 6.2 Master Formula Cheat Sheet
| Concept | Mathematical Formula | Key Variables & Units |
| :--- | :--- | :--- |
| **Dense Transformer FLOPs** | $C \approx 6 N D$ | $N$: params ($2N$ fwd + $4N$ bwd), $D$: tokens |
| **Ideal Step Time** | $T_{\text{ideal}} = \frac{6 N B}{p \cdot \pi}$ | $B$: global batch tokens, $p$: GPUs, $\pi$: dense peak $\text{FLOP/s}$ |
| **Model FLOPs Utilisation (MFU)** | $\text{MFU} = \frac{6 N \cdot (\text{tokens/s})}{p \cdot \pi} = \frac{T_{\text{ideal}}}{T_{\text{step}}}$ | Ratio of mathematical throughput to hardware peak |
| **Roofline Model & Ridge** | $P \le \min(\pi, \beta \cdot I), \quad I^* = \frac{\pi}{\beta}$ | $I = W/Q$ ($\text{FLOP/byte}$), $\beta$: bandwidth ($\text{byte/s}$) |
| **Linear Layer Intensity (BF16)** | $I = \frac{B d}{2B + d} \approx \begin{cases} B & B \ll d \\ d/2 & B \gg d \end{cases}$ | $B$: tokens per GEMM, $d$: hidden dimension |
| **DP Network Intensity (BF16)** | $I_{\text{net}} = \frac{6 N t}{4 N} = 1.5 t \ge \frac{\pi}{\beta_{\text{net}}}$ | $t$: tokens per GPU per step (independent of $N$!) |
| **Amdahl's Law (Strong Scaling)** | $S(p) = \frac{1}{s + \frac{1 - s}{p}} \xrightarrow{p \to \infty} \frac{1}{s}$ | $s$: serial fraction of $T(1)$; needs $s \le 1/p$ for $E \ge 50\%$ |
| **Amdahl Optimal Workers $p^*$** | $p^*_{\text{tree}} = \frac{T_1(1-s)\ln 2}{c}, \quad p^*_{\text{linear}} = \sqrt{\frac{T_1(1-s)}{c}}$ | $c$: communication cost per doubling (tree) or per worker (linear) |
| **Gustafson's Law (Weak Scaling)** | $S_G(p) = s + p(1 - s) = p - s(p - 1)$ | $s$: serial fraction measured on $p$ workers |
| **Karp-Flatt Serial Metric** | $e(p) = \frac{1/S(p) - 1/p}{1 - 1/p}$ | Constant $e \implies$ true serial; rising $e \implies$ growing comm/straggler |
| **Universal Scalability Law (USL)** | $C(p) = \frac{p}{1 + \sigma(p - 1) + \kappa p(p - 1)}, \quad p^* = \sqrt{\frac{1-\sigma}{\kappa}}$ | $\sigma$: contention, $\kappa$: pairwise coherency cost |
| **Gradient Noise & Critical Batch** | $B_{\text{noise}} = \frac{\text{tr}(\Sigma)}{\|G\|^2}, \quad \left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1$ | $B_{\text{crit}} = E_{\min}/S_{\min}$: batch size where $S = 2S_{\min}, E = 2E_{\min}$ |
| **Point-to-Point $\alpha-\beta$ & $n_{1/2}$** | $T(n) = \alpha + \frac{n}{\beta}, \quad n_{1/2} = \alpha \beta$ | $\alpha$: latency ($\text{s}$), $\beta$: bandwidth ($\text{B/s}$), $n_{1/2}$: $50\%$ BW size |
| **Ring All-Reduce Cost** | $T_{\text{ring}}(p, n) = 2(p - 1)\alpha + 2\frac{p - 1}{p}\frac{n}{\beta}$ | $n$: gradient bytes per rank ($2N$ in BF16) |
| **Straggler Expected Max** | $\mathbb{E}\left[\max_{i \le p} T_i\right] \approx \mu + \sigma\sqrt{2\ln p}$ | $\mu, \sigma$: mean and std dev of per-rank step time |
| **Isoefficiency Condition** | $W = K \cdot T_o(W, p), \quad K = \frac{E}{1 - E}$ | $T_o(W, p) = p T(p) - W$: total overhead across all workers |
| **Communication Overlap** | $T_{\text{step}} = T_{\text{comp}} + (1 - \eta)T_{\text{comm}}$ | $\eta = T_{\text{overlap}}/T_{\text{comm}}$: overlapped comm fraction |

## 7. Practical Code / Syntax Vignette
```python
from dataclasses import dataclass


@dataclass
class ClusterConfig:
  n_params: float = 7e9  # 7B Transformer
  global_batch_tok: int = 4_194_304
  num_gpus: int = 64
  gpu_peak_tflops: float = 989.0  # H100 BF16 dense
  achieved_gemm_tflops: float = 400.0
  net_bw_gbs: float = 50.0  # 400 Gb/s NIC per node / congested fabric
  alpha_us: float = 10.0  # 10 us latency per bucket hop
  bucket_mb: float = 25.0  # 25 MB DDP bucket cap
  overlap_eta: float = 0.70  # 70% communication overlap


def predict_training_performance(cfg: ClusterConfig):
  t_per_gpu = cfg.global_batch_tok / cfg.num_gpus
  grad_bytes = 2.0 * cfg.n_params  # BF16 gradients (14 GB)
  num_buckets = grad_bytes / (cfg.bucket_mb * 1e6)

  # 1. Ideal Step Time (100% MFU bound)
  t_ideal = (6.0 * cfg.n_params * cfg.global_batch_tok) / (
      cfg.num_gpus * cfg.gpu_peak_tflops * 1e12
  )

  # 2. Compute Time at achieved GEMM efficiency
  t_comp = (6.0 * cfg.n_params * t_per_gpu) / (cfg.achieved_gemm_tflops * 1e12)

  # 3. Ring All-Reduce Time (alpha latency + beta bandwidth terms)
  p = cfg.num_gpus
  t_comm_lat = 2.0 * (p - 1) * (cfg.alpha_us * 1e-6) * num_buckets
  t_comm_bw = 2.0 * ((p - 1) / p) * (grad_bytes / (cfg.net_bw_gbs * 1e9))
  t_comm = t_comm_lat + t_comm_bw

  # 4. Step Time with Overlap (bounded below by max(t_comp, t_comm))
  t_step = max(t_comp, t_comm, t_comp + (1.0 - cfg.overlap_eta) * t_comm)
  predicted_mfu = (t_ideal / t_step) * 100.0
  net_ai = 1.5 * t_per_gpu
  net_ridge = (cfg.achieved_gemm_tflops * 1e12) / (cfg.net_bw_gbs * 1e9)

  print(f"--- 7B Scaling Prediction (p={p} GPUs, t={int(t_per_gpu)} tok/GPU) ---")
  print(
      f"T_ideal: {t_ideal:.2f}s | T_comp: {t_comp:.2f}s | T_comm: {t_comm:.2f}s"
      f" (Lat: {t_comm_lat:.3f}s, BW: {t_comm_bw:.3f}s)"
  )
  print(f"Predicted T_step: {t_step:.2f}s | Predicted MFU: {predicted_mfu:.1f}%")
  print(
      f"Network AI: {net_ai:.0f} FLOP/B vs Network Ridge: {net_ridge:.0f}"
      f" FLOP/B ({'ABOVE' if net_ai >= net_ridge else 'BELOW'} ridge)"
  )


if __name__ == "__main__":
  predict_training_performance(ClusterConfig(num_gpus=64))
  predict_training_performance(ClusterConfig(num_gpus=512))
  predict_training_performance(ClusterConfig(num_gpus=1024))
```

## 8. Pitfalls & Gotchas
1. **Changing Multiple Knobs Simultaneously:** Enabling `torch.compile`, doubling micro-batch size, and changing `bucket_cap_mb` in a single commit makes it impossible to know which change helped and which caused a regression (e.g., SM contention slowing down overlapped GEMMs).
2. **Raising Micro-Batch Without Activation Checkpointing:** Trying to move GEMMs up the roofline by increasing micro-batch size $1 \to 4$ will immediately OOM unless paired with selective activation checkpointing (trading $\sim 25\%$ extra recompute FLOPs for a $4\times$ higher GEMM arithmetic intensity).

## 9. HPC Scorecard
* **Importance: 10/10** — Synthesizes every analytical model and profiling tool from the course into a repeatable, quantitative engineering workflow.
* **Difficulty: 7/10** — Individual steps are clear once the underlying models (Roofline, Amdahl, $\alpha-\beta$, overlap) are mastered.