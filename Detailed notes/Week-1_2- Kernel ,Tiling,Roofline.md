
In High-Performance Computing (HPC) and GPU programming, these four concepts form the core playbook for making code run as close to the laws of physics as possible.

**Kernels** are the functions that run on the GPU; **Kernel Fusion** and **Tiling** are the two primary techniques used to stop the GPU from wasting time waiting on memory; and the **Roofline Model** is the diagnostic chart that tells you _which_ bottleneck you are hitting.

## 1. What is a GPU Kernel?

_(Note: Do not confuse a **GPU Kernel** with an **OS Kernel** like the Linux Kernel. An OS kernel manages your computer's hardware; a GPU kernel is simply a math function.)_

In CPU programming, if you want to add two arrays of 10 million numbers together, you write a `for` loop that steps from `0` to `9,999,999` one by one.

In GPU programming, **you strip away the `for` loop**. Instead, you write a tiny function—called a **Kernel**—that describes the instructions for **just ONE single element** (e.g., `"Take my thread ID, load element A[i] and B[i], add them, and write to C[i]"`).

When the Host CPU "launches" that kernel onto the GPU, the GPU hardware spawns 10 million parallel threads (grouped into 32-thread **Warps**), and all of them execute that exact same kernel function simultaneously via **SIMT**.

## 2. The Core Problem: The "Memory Wall" (HBM vs. SRAM)

To understand why **Kernel Fusion** and **Tiling** exist, look at the green-and-orange pyramid on the left side of the diagram below:

![[Pasted image 20261115101200.png|700]]

		Memory Hierarchy, Tiling, and Kernel Fusion. Source: Hugging Face
		
Inside a single GPU, memory is split into two main tiers with a massive speed gap:

1. **GPU HBM (Global Memory — Green):** Huge capacity (40 GB to 192 GB), sitting next to the GPU die. Bandwidth is around **1.5 to 8 TB/s**.
    
2. **GPU SRAM (On-Chip Registers & Shared Memory — Orange):** Tiny capacity (only **~20 MB to 50 MB** across the entire chip), physically etched right next to the math units inside each Streaming Multiprocessor (SM). Bandwidth is an astonishing **19+ TB/s** (more than 10x faster than HBM!).
    

**The Golden Rule of HPC:** Doing math inside the GPU cores is almost free; **moving numbers back and forth between HBM and SRAM is slow and expensive.** Both Kernel Fusion and Tiling exist to keep data inside the orange tip (SRAM) and avoid touching the green base (HBM).

## 3. Kernel Fusion (Eliminating Round-Trips to HBM)

Suppose you write this innocent-looking line of PyTorch:`Y = ReLU(Dropout(Softmax(Mask(X))))`

### Without Kernel Fusion (Naive Execution)

By default, Python launches **4 separate GPU Kernels** one after another:

1. **Kernel 1 (`Mask`):** Reads `X` from slow **HBM** into **SRAM**, applies the mask, and **writes the entire intermediate matrix back out to HBM**.
    
2. **Kernel 2 (`Softmax`):** Wakes up, **reads that exact same matrix back from HBM** into SRAM, computes Softmax, and **writes it back to HBM**.
    
3. **Kernel 3 & 4 (`Dropout`, `ReLU`):** Repeat the exact same HBM read/write trip twice more.
    

Look at the **"PyTorch" bar chart on the right side** of the diagram above—the GPU spends 85% of its time just shuttling intermediate numbers back and forth to HBM!

### With Kernel Fusion

**Kernel Fusion** merges those 4 separate functions into **1 single "Fused Kernel"** (`Mask_Softmax_Dropout_ReLU_Kernel`).

- The GPU reads `X` from **HBM** into fast **SRAM** _once_.
    
- While the number is sitting right there in the warp's registers/SRAM, the thread immediately runs the Mask, Softmax, Dropout, and ReLU back-to-back at 19 TB/s.
    
- It writes only the final answer `Y` back to **HBM** _once_.
    
- **Result:** Look at the **"Fused Kernel" bar** on the far right of the diagram above—execution time drops from 16 ms to 2 ms without changing a single math operation! (This is what `torch.compile`, **OpenAI Triton**, and **CUTLASS** do automatically.)
    

## 4. Tiling (Slicing Giant Matrices to Fit in Tiny SRAM)

Kernel Fusion works great when operations happen element-by-element. But what if you are multiplying two giant matrices ($C = A \times B$, say $16,384 \times 16,384$)?

To compute a single row and column of $C$, every thread needs to read the same rows of $A$ and columns of $B$ over and over again. You want to cache $A$ and $B$ inside fast on-chip **SRAM (Shared Memory)** so you don't keep re-reading them from slow **HBM**—**but $A$ and $B$ are gigabytes in size, and an SM's Shared Memory (SRAM) is only ~128 to 228 Kilobytes!**

**Tiling** (also called **Blocking**) solves this capacity mismatch:

![[Pasted image 20261115101258.png]]
			GPU Memory Tiling into Shared Memory. Source: Made with Google AI
1. **Divide into Tiles:** Instead of trying to load the whole matrix from Global Memory (HBM), you chop the giant matrices into small squares called **Tiles** (e.g., $128 \times 128$ blocks that easily fit inside 64 KB of Shared Memory).
    
2. **Cooperative Load into Shared Memory:** As shown by the arrows moving from blue **Global Memory** to green **Shared Memory** in the diagram above, all threads in a Thread Block work together to fetch one orange **Tile** of $A$ and one **Tile** of $B$ from HBM into on-chip Shared Memory.
    
3. **Barrier Synchronization (`__syncthreads()`):** The dotted line labeled **Barrier Synchronization** ensures every thread finishes loading its piece of the tile into Shared Memory before any thread starts doing math.
    
4. **Data Reuse in SRAM:** All threads in the block then multiply those two tiles together inside 19 TB/s Shared Memory—reusing every loaded byte 128 times without touching HBM! They then slide the window to the next tile, accumulate the partial sums, and write the final output **Tile** back to Global Memory (`Vector C`) at the very end.
    

_(Note: As shown in the center of the first diagram, **FlashAttention** is famous because it combines **Tiling** and **Kernel Fusion**—slicing the Query, Key, and Value matrices into SRAM tiles and fusing the entire attention formula so the massive $N \times N$ attention matrix never touches HBM!)_

## 5. The Roofline Model (The Diagnostic Compass of HPC)

How do you know if your GPU kernel is slow because of **HBM Memory Bandwidth** or because of **GPU Math Cores (FLOPs)**? You use the **Roofline Model**.

First, you calculate your kernel's **Arithmetic Intensity**:

$$\text{Arithmetic Intensity} = \frac{\text{Total Math Operations Performed (FLOPs)}}{\text{Total Bytes Moved To/From HBM Memory (Bytes)}}$$

Think of **Arithmetic Intensity** as the **"math-to-memory ratio"** (how many calculations you squeeze out of every 1 byte you haul across the HBM bus). Plotting this on the X-axis against actual speed (**Performance in GFLOPs/s**) on the Y-axis creates the famous "Roofline" shape:

![[Pasted image 20261115101347.png]]

			The Roofline Performance Model. Source: Made with Google AI
### Reading the Two Regions of the Roofline

1. **The Sloped Roof — Memory-Bound Region (Teal / Left Side):**
    
    - **What lives here:** Vector addition, LayerNorm, Softmax, activation functions, and **LLM -Token Decoding (generating 1 token at a time)**.
        
    - **Why it's trapped here:** Low Arithmetic Intensity (e.g., loading two 2-byte `BF16` numbers from HBM just to do 1 addition = $0.25\text{ FLOPs/Byte}$). Your GPU's Tensor Cores are sitting 95% idle, starving for data because the **Peak Bandwidth** slope of HBM is the bottleneck.
        
    - **How to escape (move right):** Buying a GPU with more FLOPs will do **zero good** here. You must apply **Kernel Fusion**, **Tiling**, or **Quantization (FP8/INT4)** to move fewer HBM bytes per FLOP, sliding your kernel rightward out of the teal zone!
        
2. **The Flat Roof — Compute-Bound Region (Orange / Right Side):**
    
    - **What lives here:** Large Matrix Multiplications (`cuBLAS` GEMMs with large batch sizes) and **LLM Prefill (processing a whole prompt at once)**.
        
    - **Why it's here:** High Arithmetic Intensity (e.g., >200 FLOPs per byte moved from HBM). Because **Tiling** keeps data inside SRAM, the HBM bus isn't the bottleneck anymore—you have hit the flat **Peak Performance** ceiling of the GPU's physical Tensor Cores.
        
    - **How to speed up here:** Memory tricks won't help. Now you switch from `FP32` to `BF16` or `FP8` Tensor Cores (which raises the height of the flat ceiling itself) or scale across more GPUs using **NCCL**.
        
3. **The "Ridge Point" (The Corner where Slope meets Flat):**
    
    - The exact Arithmetic Intensity where the sloped line meets the flat line is the hardware's **Ridge Point** ($\text{Peak FLOP/s} \div \text{Peak HBM Bandwidth}$).
        
    - For example, on an **NVIDIA H100** ($\approx 989\text{ TFLOP/s}$ in BF16 $\div 3.35\text{ TB/s}$ HBM3 bandwidth), the Ridge Point is **$\approx 295\text{ FLOPs/Byte}$**. Any kernel performing fewer than 295 calculations for every byte it reads from HBM is **Memory-Bound** on an H100!
        

## Summary: How All 4 Concepts Connect

| **Concept**           | **Role in Optimization**                                         | **Effect on the Roofline Chart**                                                        |
| --------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **Kernel**            | A single parallel function executed by GPU Warps                 | Plots as a single dot $(x, y)$ on the Roofline graph                                    |
| **Memory Coalescing** | Making Warps read contiguous HBM addresses                       | Pushes a dot **straight UP** toward the sloped Peak Bandwidth roof                      |
| **Kernel Fusion**     | Merging multiple kernels to keep intermediates in SRAM/Registers | Cuts HBM bytes $\rightarrow$ pushes the dot **RIGHTWARD** (higher Arithmetic Intensity) |
| **Tiling**            | Loading small matrix blocks into Shared Memory (SRAM) for reuse  | Cuts HBM bytes $\rightarrow$ pushes the dot **RIGHTWARD** into the Compute-Bound zone   |

You **never** want to keep the HBM memory bus busy with back-and-forth trips! HBM is slow compared to the GPU's math cores. **Kernel Fusion** and **Tiling** trap the numbers inside the tiny, ultra-fast **SRAM cache** right next to the cores so you touch slow HBM as _little_ as possible.