NVIDIA spent nearly 20 years building this ecosystem, **CUDA is the "de facto" industry standard** (often called NVIDIA's "software moat").

To break that monopoly, the industry has built two types of alternatives:

1. **1-to-1 Vendor Clones (AMD ROCm & Intel oneAPI):** Direct, layer-for-layer replacements so code written for NVIDIA can run on AMD Instinct (MI300X/MI325X) or Intel Gaudi/Max GPUs.
    
2. **Hardware-Agnostic Abstractions (OpenAI Triton, SYCL, XLA):** Modern compilers that let you write code **once** (often in Python!) and compile it directly down to NVIDIA, AMD, Google TPUs, or Apple Silicon without touching CUDA or CUTLASS.
    

## 1. The Master Cross-Vendor Mapping Table

Every single NVIDIA tool you asked about has an exact mirror image across AMD, Intel, and the open-source ecosystem:

|**Layer / Role**|**NVIDIA (Green Team)**|**AMD ROCm (Red Team)**|**Intel oneAPI (Blue Team)**|**Cross-Vendor / Open Standards**|
|---|---|---|---|---|
|**Base Platform & Language**|**CUDA**|**ROCm / HIP**|**oneAPI / SYCL**|**OpenAI Triton**, OpenCL, Vulkan, WebGPU|
|**Standard Matrix Math (GEMM)**|**cuBLAS**|**rocBLAS / hipBLASLt**|**oneMKL** (Math Kernel Lib)|BLIS, Eigen, CLBlast|
|**Deep Learning Primitives**|**cuDNN**|**MIOpen**|**oneDNN**|XLA (Google), Apache TVM|
|**C++ Kernel Templates**|**CUTLASS**|**Composable Kernel (CK)**|**cutlass-sycl**|**OpenAI Triton**, ThunderKittens|
|**Multi-GPU Communication**|**NCCL**|**RCCL** _(pronounced "Rickle")_|**oneCCL**|**MPI** (OpenMPI/MPICH), Gloo|

## 2. AMD's Mirror Stack: ROCm (Radeon Open Compute)

Many of the world's fastest exascale supercomputers (_Frontier_ and _El Capitan_) and major cloud AI clusters (Meta, Microsoft Azure) run on **AMD Instinct GPUs (MI250X, MI300X, MI325X)**. Because AMD knew engineers wouldn't rewrite millions of lines of CUDA from scratch, they built **ROCm**—an open-source stack designed to mirror NVIDIA's stack almost 1-to-1.
![[Pasted image 20261115093759.png|488]]
AMD ROCm Software Stack. Source: AMD ROCm Documentation

Look at the **Libraries** and **Runtimes** rows in the AMD ROCm architecture diagram above to see how directly they map to NVIDIA:

- **CUDA $\rightarrow$ HIP (Heterogeneous-Compute Interface for Portability):** AMD’s C++ runtime API. Syntax-wise, it is virtually identical to CUDA (`cudaMalloc` simply becomes `hipMalloc`). AMD even provides a tool called **`hipify`** that automatically translates CUDA `.cu` files into `.hip` files. _(Fun fact: In PyTorch on an AMD GPU, you still type `tensor.to('cuda')`—PyTorch transparently maps the `'cuda'` command to AMD HIP under the hood so your scripts never break!)_
    
- **cuBLAS $\rightarrow$ rocBLAS & hipBLASLt:** AMD’s hand-tuned matrix math libraries for AMD Matrix Cores.
    
- **cuDNN $\rightarrow$ MIOpen:** AMD's open-source library for convolutions, normalization, and FlashAttention.
    
- **CUTLASS $\rightarrow$ Composable Kernel (CK):** AMD's open-source C++ template library for writing custom fused GEMM and quantization kernels on Instinct GPUs.
    
- **NCCL $\rightarrow$ RCCL (ROCm Communication Collectives Library):** Directly forked from NVIDIA's open-source NCCL! It uses the exact same API calls (`ncclAllReduce`) so PyTorch DDP and vLLM run on AMD GPUs out-of-the-box over AMD's **Infinity Fabric** (their version of NVLink).
    

_(Note on terminology: Where NVIDIA calls a 32-thread lockstep group a **Warp**, AMD calls a 64-thread lockstep group a **Wavefront**)._

## 3. The Modern Game-Changer: OpenAI Triton (Replacing CUDA & CUTLASS)

Historically, if you wanted to write a custom fused kernel (like FlashAttention or INT4 quantization), you had to spend weeks writing thousands of lines of excruciating C++ in **CUDA** or **CUTLASS**, manually managing warps, shared memory (SRAM), and memory coalescing.

In 2021, OpenAI released **Triton**—an open-source Python-based GPU language and compiler that has taken over the AI industry.

### Why Triton is Replacing Raw CUDA & CUTLASS

- **Block-Level Programming (No Manual Warps):** Instead of programming at the **SIMT thread/warp level** like CUDA, Triton lets you write kernels in **Python** at the **Tile/Block level**. You simply tell Triton: _"Load this 128x128 tile from HBM, multiply it by that tile, apply Softmax, and store it back."_
    
- **Automated Hardware Magic:** The Triton compiler automatically handles memory coalescing, SRAM shared-memory staging, Tensor Core scheduling, and warp synchronization for you—often matching or beating hand-written CUTLASS C++ in 10x fewer lines of Python.
    
- **Write Once, Run on NVIDIA, AMD, and Intel:** Because Triton compiles down to LLVM/MLIR intermediate representations, **the exact same Triton Python kernel runs natively on both NVIDIA H100s and AMD MI300Xs** without rewriting a single line of code.
    
- **Built into PyTorch:** Whenever you run `model = torch.compile(model)` in PyTorch 2.x, PyTorch uses **Triton** behind the scenes to automatically generate fused GPU kernels for your model!
    

## 4. Custom Silicon Stacks (Google TPU, AWS Trainium, Apple Metal)

Major tech companies building their own AI chips bypass the CUDA/CUTLASS paradigm entirely by using **Graph Compilers**:

- **Google TPUs $\rightarrow$ XLA (Accelerated Linear Algebra) & Pallas:** Google TPUs are not SIMT GPUs (they don't even have Warps!). They are giant **Systolic Arrays** built purely for matrix math. When you write JAX or PyTorch/XLA, Google's **XLA compiler** takes your entire neural network graph and compiles it directly into TPU machine instructions. For custom kernels (like CUTLASS), Google uses **Pallas** (an extension of JAX similar to Triton).
    
- **Apple Silicon (M1–M4 Max/Ultra) $\rightarrow$ Metal & MLX:** Apple Macs use **Unified Memory** (where the CPU and GPU share the exact same physical DRAM pool—no PCIe bus copies required!). They use **Metal Performance Shaders (MPS)** and Apple's open-source **MLX** framework instead of CUDA.
    
- **Traditional Scientific Supercomputing $\rightarrow$ MPI, OpenMP, and Kokkos:** In traditional physics/weather HPC clusters (outside of deep learning), engineers often avoid vendor lock-in by using **MPI (Message Passing Interface)** instead of NCCL for multi-node communication, and **OpenMP** or **Kokkos** to write portable C++ code that compiles across CPUs, NVIDIA GPUs, and AMD GPUs.
    

## Which One Do You Actually Need to Learn?

In practice, it depends on which layer of the stack you work at:

1. **If you train or serve models (PyTorch / vLLM / HuggingFace):** You write standard Python. You don't write CUDA, cuBLAS, or NCCL directly—PyTorch calls NVIDIA's stack on an H100, or AMD's ROCm stack on an MI300X automatically.
    
2. **If you want to write custom fast GPU kernels for LLMs today:** Learn **OpenAI Triton** first (for Python-based cross-platform speed), and study **CUDA / CUTLASS** second when you need low-level C++ control on NVIDIA hardware.
    
3. **If you manage multi-node HPC/AI clusters:** You will use **NCCL** (on NVIDIA) or **RCCL** (on AMD) for GPU-to-GPU networking, paired with **MPI** for CPU orchestration under SLURM.