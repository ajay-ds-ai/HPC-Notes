When you write a single line of PyTorch like `y = model(x)`, Python does not actually perform the math. Instead, it hands the work down through **NVIDIA’s GPU software stack**—where **CUDA** is the base programming platform, **cuBLAS**, **cuDNN**, and **CUTLASS** execute the matrix and neural network math on a single GPU, and **NCCL** synchronizes data across multiple GPUs over NVLink and InfiniBand.
![[Pasted image 20261114221818.png]]
## Quick Comparison Matrix

|**Technology**|**Full Acronym**|**Layer / Role**|**Closed or Open Source?**|**Primary PyTorch / AI Operation**|
|---|---|---|---|---|
|**CUDA**|**C**ompute **U**nified **D**evice **A**rchitecture|Foundation Platform & API|Proprietary (Closed)|`tensor.to('cuda')`, memory allocation, custom kernel launches|
|**cuBLAS**|**CU**DA **B**asic **L**inear **A**lgebra **S**ubprograms|Standard Matrix Math Library|Proprietary (Closed)|`torch.matmul()`, `nn.Linear` (GEMM operations)|
|**cuDNN**|**CU**DA **D**eep **N**eural **N**etwork library|Deep Learning Primitives|Proprietary (Closed)|`nn.Conv2d`, `nn.BatchNorm`, FlashAttention, activations|
|**CUTLASS**|**CU**DA **T**emplates for **L**inear **A**lgebra **S**ubroutines|Custom C++ Kernel Building Blocks|**Open-Source** (Header-only C++)|Custom fused kernels (vLLM, FlashAttention, FP8/INT4 quantization)|
|**NCCL**|**N**VIDIA **C**ollective **C**ommunications **L**ibrary|Multi-GPU / Multi-Node Networking|**Open-Source**|`DistributedDataParallel` (DDP), FSDP, Tensor Parallelism (`AllReduce`)|

## 1. CUDA

- **Acronym:** **C**ompute **U**nified **D**evice **A**rchitecture
    
- **Definition:** NVIDIA’s foundational parallel computing platform, compiler (`nvcc`), runtime driver, and C/C++ programming model that turns a graphics card into a general-purpose supercomputer.
    
- **Relevance to the Stack:** It sits directly on top of the physical GPU hardware. Every other library on this list (**cuBLAS**, **cuDNN**, **CUTLASS**, **NCCL**) is written _in_ CUDA.
    
- **Importance:** Before CUDA (2006), programmers had to disguise scientific math as 3D video game pixel shaders to run it on a GPU. CUDA exposes the GPU's thousands of cores, SRAM (shared memory), and HBM (DRAM) directly to developers.
    
- **Use:** Allocating GPU DRAM (`cudaMalloc`), copying tensors across the PCIe bus from Host CPU to GPU (`cudaMemcpy`), and writing custom parallel functions called **kernels**.
    

## 2. cuBLAS

- **Acronym:** **CU**DA **B**asic **L**inear **A**lgebra **S**ubprograms
    
- **Definition:** NVIDIA’s closed-source, hand-tuned implementation of the standard BLAS specification (vector addition, dot products, and matrix-matrix multiplications).
    
- **Relevance to the Stack:** Sits on top of CUDA. Since 90% of deep learning (especially LLMs) is just massive **GEMM** (**Ge**neral **M**atrix **M**ultiplication: $C = \alpha(A \times B) + \beta C$), cuBLAS is the primary workhorse for linear layers.
    
- **Importance:** Writing a naive matrix multiplication kernel in raw CUDA will only achieve about 5% of an H100 GPU's theoretical speed because of memory bottlenecks. NVIDIA engineers hand-tune cuBLAS assembly code for every GPU generation to utilize **Tensor Cores** at >85% hardware efficiency.
    
- **Use:** Automatically invoked behind the scenes whenever you call `torch.matmul(A, B)`, `torch.mm()`, or pass data through a Transformer's `nn.Linear` projection layers in FP32, BF16, FP16, or FP8.
    

## 3. cuDNN

- **Acronym:** **CU**DA **D**eep **N**eural **N**etwork library
    
- **Definition:** A GPU-accelerated library of primitives specifically built for deep neural networks.
    
- **Relevance to the Stack:** Sits alongside cuBLAS on top of CUDA. While cuBLAS handles pure matrix multiplication, **cuDNN** handles the structural operations specific to neural network architectures.
    
- **Importance:** Neural networks do more than just multiply matrices—they slide filters over images, normalize batches, apply non-linear activations (`ReLU`, `GELU`, `SiLU`), and compute scaled dot-product attention. Moving data back and forth to GPU DRAM for each small step ruins performance; cuDNN **fuses** these operations together inside fast GPU cache.
    
- **Use:** Powers `torch.nn.Conv2d` (using Winograd or FFT algorithms), `LayerNorm`, `BatchNorm`, `RNN/LSTM` cells, and hardware-accelerated **FlashAttention** graphs inside PyTorch and TensorFlow.
    

## 4. CUTLASS

- **Acronym:** **CU**DA **T**emplates for **L**inear **A**lgebra **S**ubroutines (with an extra 'S')
    
- **Definition:** An **open-source** collection of C++ template abstractions created by NVIDIA for writing high-performance matrix multiplication (GEMM) and epilogue kernels from scratch.
    

- **Relevance to the Stack (Why do we need CUTLASS if we have cuBLAS?):** **cuBLAS is a closed-source "black box."** You can call a cuBLAS matrix multiply, and it gives you the output back in DRAM. What if you want to multiply two INT4 quantized matrices, dequantize them on the fly, apply a custom rotary embedding, and pass them through a custom activation function _without_ ever writing intermediate results back to slow DRAM? You cannot modify cuBLAS source code—so you use **CUTLASS**.
    
- **Importance:** As shown in the hierarchy diagram above, CUTLASS decomposes a massive matrix multiplication into modular C++ building blocks—from the **Device** and **Kernel** level down to **Tiled MMA (Matrix Multiply-Accumulate)** and hardware Tensor Core **Atoms**. It gives AI systems engineers roughly the same blistering Tensor Core speed as cuBLAS, with 100% open-source flexibility to fuse custom operations.
    
- **Use:** The backbone of modern LLM inference and optimization frameworks. **vLLM**, **FlashAttention-2/3**, **Marlin**, and custom quantization kernels (**AWQ**, **GPTQ**, **W4A16**, **FP8**) are built using CUTLASS C++ templates.
    
![[Pasted image 20261114221845.png]]
## 5. NCCL (Pronounced _"Nickel"_)

- **Acronym:** **N**VIDIA **C**ollective **C**ommunications **L**ibrary
    
- **Definition:** An open-source library of multi-GPU and multi-node collective communication routines that is topology-aware.
    
- **Relevance to the Stack:** Connects back to the **NVLink Mesh** and **InfiniBand / Slingshot** interconnects from your first diagram. While CUDA, cuBLAS, cuDNN, and CUTLASS make **1 GPU** fast, **NCCL** makes **8 to 10,000+ GPUs** work together as a single brain.
    
- **Importance:** When training or serving a model across multiple GPUs, GPUs must constantly synchronize gradients or activations using collective operations (`AllReduce`, `AllGather`, `ReduceScatter`, `Broadcast`). NCCL automatically detects your cluster's physical wiring—figuring out which GPUs are connected by PCIe, which share an **NVLink Mesh**, and which require **GPUDirect RDMA over InfiniBand**—and builds optimal ring or tree communication paths to saturate bandwidth without CPU intervention.
    
- **Use:** In your SLURM script earlier (`module load cuda nccl`), PyTorch (`torch.distributed`) and vLLM (`--tensor-parallel-size 4`) call **NCCL** at every layer or backward pass to sum or split tensors across GPUs in microseconds.



- **`cuBLAS`** is a sealed factory engine from NVIDIA—fast, but **closed-source** (you can't open the hood to fuse custom quantization).
    
- **`CUTLASS`** is NVIDIA's **open-source C++ Lego kit** for building your own custom fused matrix kernels.
    
- **`OpenMP`** only talks to **CPU cores** on one motherboard; 
- **`NCCL`** is what talks across **GPUs**.