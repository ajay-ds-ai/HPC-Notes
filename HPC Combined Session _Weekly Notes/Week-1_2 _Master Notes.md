# High-Performance Computing (ME 766) — Weeks 1 & 2 Master Study Notes

## Administrative Announcements, Grading & Reference Material

### Course Evaluation & Project Guidelines

- **100% Project-Based Evaluation:** There are **no written mid-semester or end-semester exams**. Your entire grade is determined by the semester-long course project.
    
- **Group vs. Individual Grading:** Teams can have up to **4 members maximum**, or you can work individually. However, grading is strictly **individual**—each team must submit a documented division of work from the start, and every member must present during the final evaluation.
    
- **Timeline:** Project proposals will be collected via a Google Form and finalized **before the mid-semester week**. Final presentations and code evaluations take place during the **IIT Bombay campus immersion period** (with a hybrid online option for those unable to travel).
    
- **Selecting a Good Project:** Do not waste time writing a serial application from scratch. Start with an existing, verified, computationally heavy open-source serial codebase (taking minutes or hours to run) and focus your effort on profiling, parallelizing, and scaling it across OpenMP, MPI, and CUDA.
    

### Textbooks, Papers & Benchmarks Mentioned

- **Computer Architecture:** Hennessy & Patterson, _Computer Architecture: A Quantitative Approach_ (Primary reference for Segment 2).
    
- **GPU Programming:** Hwu, Kirk & El Hajj, _Programming Massively Parallel Processors, 4th Edition_ (Primary reference for Segment 3).
    
- **Foundational Roofline Paper:** Williams, Waterman & Patterson, _"Roofline: An Insightful Visual Performance Model"_, CACM (2009).
    
- **Course Kits & Training Material:** _NVIDIA GPU Teaching Kit_ (Modules 1, 4, 6, 13, 14, 17, 25), _NVIDIA Accelerated Data Science Kit_ (Module 21), and _ATPESC 2025_ talks (Roofline, HPCToolkit, TAU, Darshan, Exascale machines).
    
- **Supercomputing Benchmarks:**
    
    - **Top500 (`top500.org`):** Ranks the top 500 supercomputers twice a year using **HPL (High-Performance LINPACK)**, which solves dense linear equations via **GEMM**. Flagship exascale systems ($>10^{18}\text{ FLOP/s}$) include **Frontier** (ORNL, AMD Instinct), **Aurora** (Argonne, Intel Ponte Vecchio), and **El Capitan** (LLNL, AMD APUs).
        
    - **HPCG (High-Performance Conjugate Gradient):** Benchmarks sparse matrix/graph-like operations and memory bandwidth rather than pure dense math.
        
    - **Green500:** Ranks supercomputers by energy efficiency in **FLOPs per Watt**.
        

## Topic 1: Why AI is an HPC Problem (Training Arithmetic & Cluster Anatomy)

### 1. Intuitive Core Concept

A machine learning model on paper is pure mathematics, but training it is a physical process governed by hardware limits. Single machines run out of capacity in three distinct ways:

1. **The Compute Limit:** The sheer number of floating-point operations ($\text{FLOPs}$) required to train modern models takes years on a single processor.
    
2. **The Memory Capacity Limit:** The parameters, gradients, optimizer states, and activations simply do not fit into a single GPU's High-Bandwidth Memory (VRAM).
    
3. **The I/O Limit:** Massive datasets (terabytes to petabytes) cannot fit on local drives and cannot be read fast enough over standard storage buses to keep compute units fed.
    

### 2. Visual Representation: HPC Cluster & Node Topology

```
[ User Laptop ] ──(SSH)──► [ Login Node ] (Never run compute here!)
                                 │
                          (sbatch script)
                                 ▼
                        [ SLURM Scheduler ]
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
   [ Compute Node 1 ]     [ Compute Node 2 ]     [ Compute Node N ]
   ┌────────────────┐     ┌────────────────┐     ┌────────────────┐
   │ 2x Multi-Core  │     │ 2x Multi-Core  │     │ 2x Multi-Core  │
   │ CPUs (Host)    │     │ CPUs (Host)    │     │ CPUs (Host)    │
   │       │ PCIe   │     │       │ PCIe   │     │       │ PCIe   │
   │ 4-8x GPUs      │     │ 4-8x GPUs      │     │ 4-8x GPUs      │
   │ (NVLink mesh)  │     │ (NVLink mesh)  │     │ (NVLink mesh)  │
   └───────┬────────┘     └───────┬────────┘     └───────┬────────┘
           └──────────────────────┼──────────────────────┘
                                  │ (InfiniBand / Slingshot)
                                  ▼
                   [ Shared Parallel File System ] (Lustre / GPFS)
```

[[Week-1_2_HPC Cluster_Details]]  >< [[Node vs GPU in HPC]]
### 3. The Systems & Enterprise Analogy

- **Login Node & SLURM $\leftrightarrow$ Mainframe TSO/ISPF & JES2/JES3 Initiators:** You never execute heavy batch workloads interactively on a TSO login session; you submit JCL to JES, which queues the job until initiators (compute nodes) with the requested region size and tape drives become available.
    
- **Parallel File System $\leftrightarrow$ Shared DASD Farm:** Compute nodes are stateless workers; all persistent training data resides on a centralized, high-throughput parallel storage array.
    

### 4. Deep-Dive Mechanics & Mathematical Formulations

#### Rule 1: The $6PT$ Compute Rule of Thumb

Training a dense Transformer or MLP model with $P$ parameters on $T$ tokens costs approximately:

$$C \approx 6 \times P \times T \text{ FLOPs}$$

- **Breakdown:** $2PT\text{ FLOPs}$ for the forward pass (one multiply + one add per parameter per token) and $4PT\text{ FLOPs}$ for the backward pass (computing gradients with respect to both activations and weights via the chain rule).
    
- **Worked Example (LLaMA-7B):**
    
    - Given $P = 7 \times 10^9$ parameters and $T = 10^{12}$ tokens:
        
        $$C = 6 \times (7 \times 10^9) \times 10^{12} = 4.2 \times 10^{22}\text{ FLOPs}$$
        
    - A modern data-center GPU (e.g., A100/H100) sustaining $4 \times 10^{14}\text{ FLOP/s}$ ($400\text{ TFLOP/s}$) in BF16 will take:
        
        $$\text{Time} = \frac{4.2 \times 10^{22}}{4 \times 10^{14}} \approx 1.05 \times 10^8\text{ seconds} \approx \mathbf{3.3\text{ years}}\text{ on 1 GPU}$$
        

#### Rule 2: The $16P$ Memory State Rule

In mixed-precision training with the Adam optimizer, each parameter requires **16 bytes** of static memory before a single activation or batch sample is loaded:

- **BF16 Weights:** $2\text{ bytes/param}$
    
- **BF16 Gradients:** $2\text{ bytes/param}$
    
- **FP32 Master Weights:** $4\text{ bytes/param}$
    
- **FP32 Adam 1st & 2nd Moments ($m, v$):** $4 + 4 = 8\text{ bytes/param}$
    
- **Worked Example (LLaMA-7B):** $7 \times 10^9 \times 16\text{ bytes} = \mathbf{112\text{ GB}}$. Because a flagship 80 GB A100/H100 GPU holds only 80 GB, training a 7B model on one GPU is not merely slow—it is physically impossible without memory sharding or offloading.
    

[[Week-1_2- DRAM,FP and BF]]
### 5. Practical Code Vignette (`training_cost_calculator.py`)

Python

```
def analyse_training_cost(P, T, gpu_tflops=312.0, util=0.40, gpu_mem_gb=80.0):
    flops = 6 * P * T                              # Total FLOPs
    mem_gb = (16 * P) / 1e9                        # Static state in GB
    sustained_flops = (gpu_tflops * 1e12) * util   # Realistic sustained FLOP/s
    time_1_gpu_years = (flops / sustained_flops) / (86400 * 365)
    min_gpus_for_mem = -(-int(16 * P) // int(gpu_mem_gb * 1e9)) # Ceiling division
    return flops, mem_gb, min_gpus_for_mem, time_1_gpu_years
```

### 6. Pitfalls & Gotchas

- **Vendor Peak FLOP/s Marketing:** Vendors quote peak $\text{FLOP/s}$ using ultra-low precision (e.g., FP4 on DGX Spark claiming 1 PetaFLOP) with structured sparsity. Real-world dense training sustains only 30%–50% of theoretical BF16/FP16 peak.
    
- **Ignoring Activation Memory:** The $16P$ formula only accounts for static model states. Intermediate activations grow linearly with batch size and sequence length (or quadratically in unfused attention), frequently triggering Out-Of-Memory (OOM) errors.
    

### 7. HPC Scorecard

- **Importance:** **10 / 10** — Back-of-the-envelope capacity planning ($6PT$ and $16P$) is the first step in sizing any AI infrastructure or research experiment.
    
- **Difficulty:** **2 / 10** — Simple arithmetic, though remembering the exact byte breakdown of mixed-precision Adam states requires attention.
    

## Topic 2: Inside the Machine (Von Neumann, Memory Hierarchy & Cache Locality)

### 1. Intuitive Core Concept

In the **von Neumann architecture**, instructions and data share a single memory space and travel back and forth to the CPU over a physical bus. Over the last 40 years, CPU arithmetic speed grew exponentially while DRAM access speed grew at a snail's pace. This gap is the **Memory Wall (Von Neumann Bottleneck)**: processors spend most of their lives idling, waiting for data to arrive from RAM.

Furthermore, single-core clock speeds hit a ceiling around **2005** at $3\text{–}4\text{ GHz}$:

- **Moore's Law** (transistor density doubling every ~18–24 months) continued, approaching atomic/nanometer limits.
    
- **Dennard Scaling** (reducing voltage and current proportionally as transistors shrink so power density stays constant) **died around 2005** because voltage could no longer drop without losing the threshold distinction between binary `0` and `1`. Higher clocks now melt the chip (**The Power Wall**).
    

To work around the Memory Wall, hardware engineers built a pyramid of **caches** (small, ultra-fast SRAM banks sitting right next to the compute cores) that exploit two forms of locality:

- **Temporal Locality:** Reusing the exact same variable repeatedly (e.g., the constant $\pi$ in a loop).
    
- **Spatial Locality:** Using neighboring memory addresses immediately after accessing an element (because hardware always fetches a full **64-byte cache line**—16 single-precision `float`s—at a time).
    

### 2. Visual Representation: Memory Hierarchy & Cache Line Strides

```
THE MEMORY PYRAMID (Top = Fast/Tiny, Bottom = Slow/Huge)
┌──────────────────────────────────────────┐
│ 1. Registers     (~0.5 ns | Bytes/KBs)   │
├──────────────────────────────────────────┤
│ 2. L1 / L2 Cache (~1-4 ns | 64KB-1MB)    │
├──────────────────────────────────────────┤
│ 3. L3 Cache      (~20 ns  | 16MB-64MB)   │
├──────────────────────────────────────────┤
│ 4. Main DRAM     (~100 ns | 64GB-1TB)    │
├──────────────────────────────────────────┤
│ 5. NVMe / PFS    (~100 us | TBs-PBs)     │
└──────────────────────────────────────────┘

CACHE LINE ACCESS (64 Bytes = 16 FP32 Floats)
• Row-Major Loop (Stride-1):
  [A00|A01|A02|...|A0_15]
  └──► 1 Memory Fetch = 16 Contiguous Cache Hits!

• Column-Major Loop in C (Stride-N):
  [A00|xxx|xxx|...] (Drops remaining 15 floats)
       │ (Jumps N elements in RAM)
       ▼
  [A10|xxx|xxx|...]
  └──► 16 Fetches = 16 Cache Misses! (3-5x Slower)

```

### 3. The Systems & Enterprise Analogy

- **Clock Signal $\leftrightarrow$ Tanpura Drone in Classical Music:** Just as a Tanpura provides the continuous reference pitch and temporal pulse for a Bansuri player, the CPU clock wave synchronizes when logic gates open and latch.
    
- **Cache Hierarchy $\leftrightarrow$ Mumbai Real Estate & Warehousing:** Keeping inventory in a tiny shop in South Mumbai (Registers/L1) is astronomically expensive per square foot, so you only stock items ordered every hour. Massive bulk inventory sits in a 10-acre warehouse outside the city limits (DRAM/SSD)—cheap, huge, but slow to transport.
    
- **Cache Line (64 Bytes) $\leftrightarrow$ Pulling an Entire File Folder:** If you walk to a filing cabinet to read Page 1 of a report, you bring the whole 16-page folder to your desk. Reading Pages 2–16 next is instant (Stride-1 Hit). Walking back to put the folder away after reading only Page 1 to grab a different folder is Stride-$N$ thrashing.
    

### 4. Deep-Dive Mechanics & Latency Table

|**Hardware / Storage Tier**|**Typical Latency**|**Relative Penalty**|
|---|---|---|
|**L1 Cache**|$\sim 1\text{ ns}$|$1\times$|
|**L2 Cache**|$\sim 4\text{ ns}$|$4\times$|
|**L3 Cache**|$\sim 20\text{ ns}$|$20\times$|
|**Main Memory (DRAM)**|$\sim 100\text{ ns}$|$100\times$|
|**GPU Kernel Launch Overhead**|$\sim 5\text{–}10\ \mu\text{s}$|$10,000\times$|
|**Cluster Network Round-Trip**|$\sim 1\text{–}10\ \mu\text{s}$|$1,000\text{–}10,000\times$|
|**NVMe SSD I/O**|$\sim 100\ \mu\text{s}$|$100,000\times$|

- **Energy Cost of Data Movement:** Moving a single word off-chip to DRAM consumes roughly **$100\times$ more electrical energy** ($V = IR$ wire capacitance charging) than performing a floating-point calculation on it inside the ALU. Optimizing for cache locality simultaneously reduces cloud bills and thermal throttling.
    
- **Instruction-Level Parallelism (ILP):** Hardware automatically attempts to hide latency via **pipelining** (assembly-line instruction stages), **superscalar issue** (multiple ALUs per core), **out-of-order execution**, and **branch prediction** (guessing `if/else` outcomes; a misprediction flushes the pipeline and wastes $\sim 15\text{–}20\text{ cycles}$). However, loop-carried dependencies (e.g., `A[i+1] = A[i] + B[i]`) completely break ILP and SIMD.
    

### 5. Practical Code Vignette (`cache_locality.c`)

C stores 2D arrays in **row-major** order (`A[i][j]` and `A[i][j+1]` sit next to each other in physical RAM; Fortran uses column-major):

C

```
// GOOD: Row-Major (Stride-1) -> ~0.020 sec (100% cache line utilization)
for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
        sum += A[i][j];
    }
}

// BAD: Column-Major in C (Stride-N) -> ~0.067 sec (3.4x slower for identical FLOPs!)
for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
        sum += A[i][j];
    }
}
```

- **Deep Learning Connection:** This exact mechanism dictates why **NCHW** vs. **NHWC** tensor memory layouts dramatically alter convolution and attention speeds depending on whether spatial or channel reductions are performed in the innermost loop.
    

### 6. HPC Scorecard

- **Importance:** **10 / 10** — Memory layout and cache locality provide 3x–10x speedups for zero hardware cost.
    
- **Difficulty:** **4 / 10** — Easy to grasp in 2D arrays; requires care when reasoning about 4D tensors (`N, C, H, W`) and matrix transpositions.
    

## Topic 3: GPUs, SIMT Execution & The Accelerator Ecosystem

### 1. Intuitive Core Concept

CPUs and GPUs embody two opposite design philosophies:

- **CPU (Sports Car / Latency Engine):** Dedicates most of its silicon area to massive L1/L2/L3 caches, complex branch predictors, and out-of-order control logic so a single thread finishes as fast as possible.
    
- **GPU (Cargo Ship / Throughput Engine):** Strips away large caches and complex branch predictors, dedicating the vast majority of silicon transistors to thousands of simple arithmetic lanes (ALUs). It tolerates high memory latency by keeping thousands of threads in flight simultaneously.
    

### 2. Visual Representation: GPU Hardware & Memory Hierarchy

```
[ PyTorch Script: a @ b ]
           │
           ▼
[ cuBLAS / cuDNN / CUTLASS / NCCL ]  ◄── Middleware Libraries (99% of optimization lives here!)
           │
           ▼
[ CUDA Runtime & Driver ]
           │
           ▼
[ GPU Device (Grid of Thread Blocks) ]
  ├── Global Memory (HBM: ~80 GB, ~2-3 TB/s bandwidth, high latency)
  ├── L2 Cache (Shared across all SMs)
  └── Streaming Multiprocessors (SMs)
        ├── Shared Memory / L1 (Programmer-managed fast SRAM scratchpad per Block)
        ├── Register File (Fastest, private per Thread)
        └── Warp Schedulers (Executes 32 Threads in lockstep SIMT)
```

[[Week-1_2-Cu Middleware libraries]]

[[Week-1_2 - Alternative to CUDA]]



### 3. The Systems & Enterprise Analogy

- **SIMT Thread Block on an SM $\leftrightarrow$ 512 Workers in a Hall with 32 Desks:** Imagine a job of 4,096 items split into 8 **Thread Blocks** of 512 workers each. One block of 512 workers enters a hall (**Streaming Multiprocessor / SM**) that has a shared whiteboard (**Shared Memory**) and 32 desks (**CUDA Cores/Lanes**). Workers sit at the 32 desks in lockstep groups of 32 (**Warps**). If Group 1 stalls waiting for a ledger from the main warehouse (**HBM**), the floor manager (**Warp Scheduler**) instantly swaps Group 2 onto the desks with zero idle desk time (**Latency Hiding**).
    
[[Week-1_2- SIMT,HBM,Warp]] 
### 4. Deep-Dive Mechanics & Hardware Rules

1. **Coalesced Memory Access:** When all 32 threads in a warp read consecutive memory addresses (`Thread 0 -> A[0]`, `Thread 1 -> A[1]`), the memory controller merges the 32 requests into a **single wide memory transaction**. Scattered/strided reads force 32 separate bus transactions, slashing bandwidth by >10x.
    
2. **Warp Divergence & Tensor Padding:** Because all 32 threads in a warp share a single instruction pointer, an `if/else` branch that splits a warp forces the hardware to serialize execution—running the `if` path with `else` threads masked out, then running the `else` path. Furthermore, matrix dimensions like $999 \times 999$ cause misaligned warps and disable Tensor Cores; padding dimensions to multiples of 8, 16, or powers of 2 (e.g., $1024 \times 1024$) runs faster despite doing extra dummy math.
    
3. **Tensor Cores & Mixed Precision:** Tensor Cores are fixed-function hardware units that execute a small matrix multiply-accumulate (e.g., $4 \times 4$ or $16 \times 16$) in a **single clock instruction** using reduced precision (BF16/FP16/TF32 inputs) with FP32 accumulation.
    
    - _Why FP32 $\to$ BF16 yields ~1.8x instead of 2.0x speedup:_ While memory traffic halves, you still incur overhead from FP32 master weight accumulation, loss-scaling/casting operations, and non-GEMM layers.
        
4. **Host-to-Device (PCIe) Bottleneck:** Moving data between CPU RAM and GPU HBM crosses the PCIe bus ($\sim 16\text{–}64\text{ GB/s}$), which is **30x–50x slower** than GPU HBM ($\sim 2\text{–}3\text{ TB/s}$).
    
    - **Golden Rule:** Transfer data to the GPU once, use **pinned (page-locked) host memory** for asynchronous DMA transfers, overlap copies with compute via **CUDA Streams**, and **never** call `.cpu()` or `.item()` inside a PyTorch training loop (which forces a full GPU-to-CPU synchronization stall every step).
        
5. **Interconnect Bandwidth Hierarchy:**
    
    - **HBM (On-GPU VRAM):** Terabytes/sec ($\sim 2,000\text{–}3,000\text{ GB/s}$).
        
    - **NVLink / XGMI (GPU-to-GPU within a node):** Hundreds of GB/s ($\sim 300\text{–}900\text{ GB/s}$), bypassing the slow CPU PCIe tree.
        
    - **PCIe (CPU $\leftrightarrow$ GPU):** Tens of GB/s ($\sim 16\text{–}64\text{ GB/s}$).
        
    - **InfiniBand / Slingshot (Node-to-Node HPC Fabric):** Tens of GB/s ($\sim 25\text{–}100\text{ GB/s}$, using GPUDirect RDMA to go straight from GPU to NIC).
        
    - **Commodity Ethernet:** Single-digit GB/s ($\sim 1\text{–}10\text{ GB/s}$).
        
6. **The Accelerator Zoo:**
    
    - **Google TPUs:** Built around hardware **systolic arrays** that pump matrix data rhythmically through a 2D grid of multipliers without touching registers between steps.
        
    - **Wafer-Scale (Cerebras):** Uses an entire 300mm silicon wafer as one giant chip, keeping all weights in massive on-chip SRAM to eliminate the off-chip memory wall entirely (similar in spirit to Apple M-series unified on-package memory).
        
    - **Dataflow (Groq, SambaNova):** Maps the computational graph spatially across the chip for ultra-low deterministic inference latency.
        
    - **FPGAs (Field Programmable Gate Arrays):** Reconfigurable hardware logic gates ideal for fixed-latency niche algorithms (e.g., high-frequency trading switches at ~5 ns latency or custom crypto hashing).
        

### 5. HPC Scorecard

- **Importance:** **10 / 10** — Understanding warps, Tensor Core alignment rules, PCIe bottlenecks, and NVLink topologies separates engineers who achieve 60% MFU (Model FLOPs Utilization) from those stuck at 8%.
    
- **Difficulty:** **7 / 10** — Coordinating shared memory tiling, occupancy limits, and asynchronous CUDA streams requires solid systems thinking.
    

## Topic 4: Parallel Computing Models, 4D AI Parallelism & Load Balancing

### 1. Intuitive Core Concept

When a problem exceeds a single processor, we split the work using three primary decomposition strategies:

- **Data Decomposition:** Identical operations run concurrently on different slices of data (e.g., Data-Parallel training across batches).
    
- **Task Decomposition:** Different functional operations run concurrently (e.g., CPU workers loading and augmenting Batch $k+1$ while the GPU computes Batch $k$).
    
- **Pipeline Decomposition:** Assembly-line stages where each processor holds a subset of layers and passes intermediate activations to the next stage.
    

### 2. Visual Representation: The Four Parallelisms of Deep Learning

```
1. DATA PARALLELISM (DDP)
   • Splits : The Batch across GPUs
   • Syncs  : Gradients via All-Reduce every step

2. TENSOR / MODEL PARALLELISM (Intra-Layer)
   • Splits : Individual Weight Matrices
   • Syncs  : Activations within every layer
   • Needs  : High-speed NVLink (Intra-node)

3. PIPELINE PARALLELISM (Inter-Layer)
   • Splits : Layer Stack across GPUs/Nodes
   • Syncs  : Activations at stage boundaries

4. EXPERT PARALLELISM (MoE)
   • Splits : Routed Sub-Networks (Experts)
   • Syncs  : Tokens via All-to-All collective
```

### 3. Deep-Dive Mechanics & Mathematical Formulations

#### Granularity & The Communication-to-Computation Ratio

The golden metric governing all distributed algorithms is:

$$\text{Ratio} = \frac{T_{\text{comm}}}{T_{\text{comp}}}$$

- **Fine-Grained Parallelism:** Small tasks with frequent communication. Easy to load-balance, but high communication overhead ($T_{\text{comm}} / T_{\text{comp}}$ explodes).
    
- **Coarse-Grained Parallelism:** Large independent tasks with rare communication. Low communication overhead, but susceptible to load imbalance.
    
- **Why Large Batch Sizes & Gradient Accumulation Scale Better:** Increasing the per-GPU batch size increases $T_{\text{comp}}$ linearly while the size of the gradient `All-Reduce` ($T_{\text{comm}}$, which depends only on parameter count $P$) stays completely constant, driving $T_{\text{comm}} / T_{\text{comp}}$ down.
    

#### Synchronization Hazards & Stragglers

- **The Straggler Effect (Barriers):** Collective operations like `All-Reduce` act as global hardware barriers—every GPU must wait for the **slowest worker** to finish its local computation before global gradient averaging can complete. A single GPU experiencing **thermal throttling** (due to a dusty heatsink or poor airflow) slows down the entire 1,000-GPU cluster.
    
- **Static vs. Dynamic Load Balancing:**
    
    - _Static Assignment:_ Divide 10,000 items into 10 fixed bags of 1,000 at the start. Minimal overhead, but fails if tasks have variable cost or nodes are heterogeneous.
        
    - _Dynamic Assignment (Task Queue / Work Stealing):_ Hand out small bags of 100 items on demand as workers finish. Essential for irregular workloads.
        
    - _ML Load Balancing:_ Variable sequence lengths in LLMs cause fast GPUs to wait for the GPU holding the longest prompt. **Sequence bucketing** (sorting datasets by token length before batching) minimizes padding waste and balances load across ranks.
        
- **Embarrassingly Parallel Workloads:** Tasks requiring **zero inter-task communication** (e.g., hyperparameter grid searches, cross-validation folds, batch inference across independent video frames). Never write complex MPI code for these; run them as SLURM **array jobs**.
    

### 4. Classroom Case Studies (From Session 4)

- **Case 1 (Amdahl Calculation):** A training step spends **70% in GPU compute**, **20% in data loading**, and **10% in gradient sync**. If you parallelize _only_ the GPU compute across infinite GPUs, the serial fraction is $f = 0.20 + 0.10 = 0.30$. By Amdahl's Law, maximum theoretical speedup is $S_{\max} = \frac{1}{0.30} = \mathbf{3.33\times}$.
    
- **Case 2 (8-GPU Scaling):** Scaling from 1 to 8 GPUs yields a $5.5\times$ speedup. Parallel efficiency is $E(8) = \frac{5.5}{8} = \mathbf{68.75\%}$. The missing $2.5\times$ is lost to serial data loading, PCIe transfers, and `All-Reduce` gradient communication.
    

### 5. HPC Scorecard

- **Importance:** **9 / 10** — Selecting the right mix of 3D/4D parallelism (mapping Tensor Parallelism to intra-node NVLink and Data/Pipeline Parallelism to inter-node InfiniBand) is the core architecture problem of distributed AI.
    
- **Difficulty:** **6 / 10** — Conceptually clear; debugging deadlocks and stragglers across nodes requires strong profiling discipline.
    

[[Week-1_2- Kernel ,Tiling,Roofline]]

## Topic 5: Performance Measurement, The Roofline Model & Profiling

### 1. Intuitive Core Concept

**First Rule of HPC:** _Measure, do not guess._ Human intuition—even expert intuition—about where a program spends its time is frequently wrong.

To evaluate code performance scientifically, we need two things:

1. **A Frame of Reference (The Roofline Model):** Knowing your code ran in 1 hour tells you nothing about whether it is well-optimized or terrible. Just like comparing your car's actual fuel mileage (e.g., 5 km/L) against the manufacturer's rated ceiling (20 km/L), the **Roofline Model** plots your kernel's achieved performance ($\text{GFLOP/s}$) against the hardware's absolute physical limits (Peak Memory Bandwidth and Peak Compute $\text{FLOP/s}$) on a 2D graph.
    
2. **Eyes Inside the Black Box (Profilers):** Just like auditing a monthly bank statement to cut a ₹25,000/month restaurant habit rather than obsessing over a ₹10 daily cup of chai, a **profiler** ranks every function and kernel in descending order of execution time so you only optimize the top 5% of code that consumes 99% of runtime.
    

### 2. Visual Representation: The Roofline Model & Profiler Timeline

```
THE ROOFLINE MODEL (Log-Log Axes)
  • Y-Axis : Achieved Performance (GFLOP/s)
  • X-Axis : Arithmetic Intensity (FLOP/Byte)

  [ Slanted Roof ] : Memory Bandwidth Limit
    • Formula : Bandwidth x Intensity
    • Kernels : SAXPY, LayerNorm, Softmax, GELU
    • Fix     : Kernel Fusion, Tiling, BF16

  [ Ridge Point ]  : Machine Balance Corner
    • Where memory roof meets compute roof

  [ Flat Roof ]    : Peak Compute Limit
    • Formula : Peak Hardware FLOP/s
    • Kernels : Large Dense GEMM, Conv2D
    • Fix     : Tensor Cores, Lower Precision

PROFILER TIMELINE (Nsight Systems View)
  Time ──────────────────────────────────────►
  CPU  : [Load B1]          [Load B2]
  Copy :          [Copy B1]          [Copy B2]
  GPU  :                   [Comp B1]──[ GAP! ]
                                         ▲
                      Idle GPU stall! Fix by
                      overlapping Copy & Compute.
```

### 3. Deep-Dive Mechanics & Mathematical Formulations

#### Arithmetic Intensity ($I$) & The Roofline Equation

**Arithmetic Intensity ($I$)** is an algorithmic property measuring how much math is performed per byte transferred from memory:

$$I = \frac{\text{Total FLOPs Performed}}{\text{Total Bytes Moved from/to Memory}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

The **Roofline Ceiling** for any kernel with intensity $I$ on a machine with Peak Compute $F_{\text{peak}}$ ($\text{FLOP/s}$) and Peak Memory Bandwidth $B_{\text{peak}}$ ($\text{Bytes/s}$) is:

$$\text{Achievable FLOP/s} = \min\left( F_{\text{peak}}, \; B_{\text{peak}} \times I \right)$$

- **Worked Example — SAXPY ($y_i = a \cdot x_i + y_i$ on $n$ single-precision `float`s):**
    
    - **Math per element:** 1 multiply ($a \cdot x_i$) + 1 add ($+ y_i$) = $2\text{ FLOPs}$.
        
    - **Memory traffic per element:** Read $x_i$ ($4\text{ B}$) + Read $y_i$ ($4\text{ B}$) + Write $y_i$ ($4\text{ B}$) = $12\text{ Bytes}$ (constant scalar $a$ stays in a register).
        
    - **Arithmetic Intensity:**
        
        $$I = \frac{2n\text{ FLOPs}}{12n\text{ Bytes}} = \frac{1}{6} \approx \mathbf{0.17\text{ FLOP/Byte}}$$
        
    - **Verdict:** Hopelessly **memory-bound** on every processor ever built. It sits far to the left on the slanted bandwidth roof.
        

#### How to Read Your Position on the Roofline

1. **Left of the Ridge Point (Under the Slanted Roof $\to$ Memory-Bound):** You are bottlenecked by memory bandwidth. _Fixes:_ Kernel fusion, cache tiling/locality, or reducing precision (FP32 $\to$ BF16/FP8) to cut byte movement.
    
2. **Right of the Ridge Point (Under the Flat Roof $\to$ Compute-Bound):** You have plenty of data reuse and are limited by ALU math speed. _Fixes:_ Enable Tensor Cores, use lower-precision math instructions, or use a lower-complexity algorithm.
    
3. **Far Below the Roofline:** Your code has severe launch overhead, thread starvation, false sharing, or uncoalesced memory strides.
    
4. **ROI Engineering Judgment:** If your kernel is already at 95% of the Roofline ceiling, stop optimizing unless your monthly cloud bill is ₹100 Crore (where a 5% gain saves ₹5 Crore/month).
    

### 4. Practical Code Vignette: Timing GPU Code Correctly (`timing_correctly.py`)

Because GPU kernel launches are **asynchronous** (the CPU enqueues the kernel and immediately moves to the next Python line in microseconds), timing without explicit synchronization measures only the launch overhead, not the execution:

Python

```
import time, torch

# ❌ WRONG: Times the asynchronous CPU launch (~10 microseconds), NOT the GPU work!
t0 = time.time()
out = model(x)
dt_wrong = time.time() - t0

# ✅ RIGHT: 1. Warmup (JIT, cuDNN autotuning, memory allocator) -> 2. Sync -> 3. Loop & Average
for _ in range(10):
    _ = model(x)

torch.cuda.synchronize()          # Wait for warmup to finish completely
t0 = time.time()
for _ in range(50):
    _ = model(x)
torch.cuda.synchronize()          # Wait for all 50 steps to finish before stopping clock!
dt_right = (time.time() - t0) / 50
```

### 5. The HPC Profiling & Diagnostic Toolkit

#### Sampling vs. Instrumentation

- **Sampling Profilers:** Periodically interrupt the program to record the call stack. Low overhead, statistical—always use this **first** to discover unexpected hotspots.
    
- **Instrumentation Profilers:** Insert explicit timer probes/hooks around specific code regions. Exact counts, higher overhead—use **second** once sampling points you to the culprit function.
    

#### Tool Matrix Across the Stack

|**Profiler / Tool**|**Target Layer**|**Primary Diagnostic Use Case**|
|---|---|---|
|**`time` / Python Timers**|Whole Program|First end-to-end wall-clock baseline.|
|**`nvidia-smi`**|GPU Device|Quick health check, VRAM usage, thermal state.|
|**Linux `perf` / Intel VTune**|CPU Hardware|CPU hotspots, cache misses, page thrashing, false sharing.|
|**PyTorch Profiler**|ML Framework|Operator-level timing and `DataLoader` bottlenecks.|
|**NVIDIA Nsight Systems (`nsys`)**|Node Timeline|Visualizing CPU-GPU gaps, stream overlap, and NCCL communication.|
|**NVIDIA Nsight Compute (`ncu`)**|Single GPU Kernel|Deep hardware counters: warp occupancy, Roofline position, coalescing.|
|**HPCToolkit / TAU**|Multi-Node Cluster|Sampling and performance tracing across MPI ranks.|
|**Darshan**|Storage I/O|Profiling parallel file system read/write bottlenecks at scale.|

#### Diagnostic Triage Table (Compute vs. Memory vs. I/O Bound)

|**Observed Evidence**|**Bottleneck Diagnosis**|**Immediate Engineering Fix**|
|---|---|---|
|High $\text{FLOP/s}$, close to Compute Roof|**Compute-Bound**|Enable Tensor Cores (`autocast`), lower precision.|
|High GPU Util %, Low $\text{FLOP/s}$, High Bandwidth|**Memory-Bound**|Fuse kernels (`torch.compile`), improve layout/locality.|
|GPU Utilization low/bursty (30–60%), CPU 100% busy|**I/O or Loader-Bound**|Increase `num_workers`, enable `pin_memory`, prefetch/cache.|
|Both GPU and CPU idle (gaps in timeline)|**Sync / Launch-Bound**|Remove `.item()`/`.cpu()`, increase batch size, use CUDA Graphs.|
|Good 1-GPU speed, poor multi-GPU scaling|**Communication-Bound**|Overlap `All-Reduce` with backward pass, accumulate gradients.|

### 6. Pitfalls & Gotchas

- **The `nvidia-smi` 100% Utilization Lie:** `nvidia-smi` "GPU-Util" only reports the percentage of time _at least one kernel_ was active on the GPU during the sampling window—not how many ALUs were actually used. Launching a tiny 1-thread loop shows `100%` utilization while achieving `<0.1%` of peak $\text{TFLOP/s}$. Always verify achieved $\text{FLOP/s}$ and memory bandwidth in Nsight Compute.
    

### 7. HPC Scorecard

- **Importance:** **10 / 10** — The empirical loop (**Measure $\to$ Classify $\to$ Change One Thing $\to$ Re-measure**) is the backbone of all performance engineering and your mandatory project methodology.
    
- **Difficulty:** **5 / 10** — Running profilers and reading timelines takes practice, but the Roofline and triage rules provide a deterministic roadmap.
    

## Actionable Pre-Lab Checklist (For Week 2/3)

1. **Compile & Run `cache_locality.c`:** Measure the row-major vs. column-major runtime ratio on your Mac and document why the cache line stride causes it.
    
2. **Benchmark a Training Step Properly:** Add a 10-step warmup, insert synchronization barriers, and report the mean and variance across 50 steps.
    
3. **Calculate $6PT$ vs. Peak:** Compute the theoretical $\text{FLOPs}$ for a test model and compare achieved $\text{FLOP/s}$ against your hardware peak.
    
4. **Run `amdahl_gustafson.py`:** Estimate the serial fraction $f$ (e.g., data loader share) of a script and generate the 1-to-256 worker scaling table.
    
