In High-Performance Computing (HPC) and AI, **DRAM** is the physical hardware memory that holds your numbers, while **FP16** and **BF16** are the mathematical formats used to shrink those numbers so they take up half the space in DRAM and compute twice as fast.

Here is the exact breakdown of the acronyms first:

- **DRAM** = **D**ynamic **R**andom-**A**ccess **M**emory
    
- **FP** = **F**loating **P**oint (standard scientific representation of decimals in binary, like **FP32** or **FP16**)
    
- **BF** = **B**rain **F**loating Point (created by **Google Brain** specifically for deep learning, as in **BF16**)
    
- **16 / 32 / 8** = The number of **bits** (0s and 1s) used to store a single number in memory (16 bits = 2 bytes; 32 bits = 4 bytes).
    
## 1. What is DRAM? (Dynamic Random-Access Memory)

**DRAM** is the main working memory of both CPUs and GPUs. It is the physical silicon chip where active code, model weights, gradients, and data batches live while a program is running.

### Why is it called "Dynamic" and "Random-Access"?

- **Random-Access:** The processor can read or write to any memory address directly in roughly the same amount of time, regardless of where the data sits physically on the chip (unlike a hard drive or tape, where you have to seek sequentially).
    
- **Dynamic:** Each bit of data (0 or 1) is stored as an electrical charge in a microscopic **capacitor** paired with a **transistor**. Because tiny capacitors naturally leak electricity over milliseconds, the memory controller must constantly recharge ("refresh") them thousands of times per second. If you cut power, the data vanishes instantly (volatile memory).
    
- **DRAM vs. SRAM (Cache):** Inside a CPU or GPU core, there is also **SRAM** (Static RAM, used for L1/L2 cache or GPU shared memory). SRAM uses 6 transistors per bit instead of a leaky capacitor—it is 10x faster than DRAM, doesn't need refreshing, and sits right next to the math units, but it is massive and expensive (usually only a few megabytes per chip). **DRAM** uses 1 transistor + 1 capacitor per bit, allowing manufacturers to pack 80 GB to 1,000+ GB onto a server.
    

### The Two Flavors of DRAM in an HPC Node

Referring back to the cluster diagram from earlier, an HPC Compute Node actually contains two separate pools of DRAM connected by the PCIe bus:

1. **Host DRAM (System RAM):** The **DDR5** memory sticks plugged into the motherboard next to the **2x Multi-Core CPUs**. A typical compute node has **512 GB to 2 TB** of DDR5 DRAM, operating at a bandwidth of roughly **200–400 GB/s**.
    
2. **Device DRAM (GPU VRAM / HBM):** The memory soldered directly onto the GPU package. Data-center GPUs (like the NVIDIA H100 or B200) use a specialized 3D-stacked DRAM called **HBM (High Bandwidth Memory)**. Instead of laying memory chips flat on a board, HBM stacks DRAM dies vertically like a skyscraper and connects them to the GPU via an ultra-wide silicon interposer, delivering **3,350 GB/s to 8,000 GB/s (3.3–8 TB/s)** of bandwidth.


## 2. How Computers Store Decimals: What "Floating Point" (FP) Means

Computers only understand 0s and 1s. To store real numbers with decimals (like `0.00045` or `65504.0`), hardware uses **Floating Point (FP)** representation—which is basically **binary scientific notation**:

$$\text{Value} = (-1)^{\text{Sign}} \times 2^{(\text{Exponent} - \text{Bias})} \times (1.\text{Mantissa})$$

Every floating-point number is divided into three sections of bits, as shown in the bit-layout diagram below:

![[Pasted image 20261114220739.png]]

1. **Sign Bit (Blue — always 1 bit):** Determines whether the number is positive (`0`) or negative (`1`).
    
2. **Exponent Bits (Green — controls Range):** The power of 2. **More exponent bits = a vastly wider dynamic range** (ability to represent both astronomically huge numbers and microscopically tiny numbers near zero without crashing).
    
3. **Mantissa / Fraction Bits (Red — controls Precision):** The significant digits after the decimal point. **More mantissa bits = finer precision** (knowing the difference between `3.1415926` and `3.14`).
    

## 3. FP32 vs. FP16 vs. BF16 Explained

For decades, scientific computing defaulted to **FP32 (Single Precision)**. Every single number took up **32 bits (4 bytes)** of DRAM.

However, when training massive neural networks with billions of parameters, researchers realized two things:

1. **DRAM Capacity Bottleneck:** Storing 70 billion parameters in FP32 requires $70 \times 4 = 280\text{ GB}$ just for the weights alone. Cutting the bit-width in half to 16 bits (**2 bytes**) instantly cuts DRAM usage in half ($140\text{ GB}$) and doubles memory bandwidth speed.
    
2. **Hardware Tensor Cores:** Modern GPUs have specialized matrix-math engines (Tensor Cores) that execute **16-bit** matrix multiplications **2x to 4x faster** than 32-bit math.
    

This gave rise to two competing 16-bit formats: **FP16** and **BF16**. Look closely at the green (exponent) and red (mantissa) sections in the diagram above to see how they differ:

### FP32 (32-Bit Floating Point — "Single Precision")

- **Bit Split:** 1 Sign | **8 Exponent** | **23 Mantissa** (4 Bytes in DRAM)
    
- **Max / Min Positive Value:** $\approx 3.4 \times 10^{38}$ down to $1.17 \times 10^{-38}$
    
- **Role:** The traditional baseline. Very accurate and has a massive dynamic range, but consumes twice the DRAM bandwidth and capacity of 16-bit formats. Typically used today only for master weight updates or critical accumulation steps.
    

### FP16 (16-Bit Floating Point — IEEE "Half Precision")

- **Bit Split:** 1 Sign | **5 Exponent** | **10 Mantissa** (2 Bytes in DRAM)
    
- **Max / Min Positive Value:** $\approx 65,504$ down to $6.1 \times 10^{-5}$
    
- **The Catch (Overflow & Underflow):** Because FP16 only allocates **5 bits** to the exponent, its dynamic range is dangerously narrow.
    
    - If any intermediate number or gradient during training exceeds **65,504**, FP16 **overflows** to `Infinity` (`Inf`), which immediately turns your entire model into `NaN` (Not a Number) and ruins the training run.
        
    - Conversely, tiny gradients smaller than $0.00000006$ **underflow** to `0`, causing the model to stop learning.
        
- **Workaround:** Training in FP16 requires complex **"Loss Scaling"** (multiplying gradients by a factor to keep them inside FP16's narrow window, then unscaling them later).
    

### BF16 (16-Bit Brain Floating Point — `bfloat16`)

- **Bit Split:** 1 Sign | **8 Exponent** | **7 Mantissa** (2 Bytes in DRAM)
    
- **Max / Min Positive Value:** $\approx 3.4 \times 10^{38}$ down to $1.17 \times 10^{-38}$ (Identical to FP32!)
    
- **Why Google Brain Invented It:** Deep learning researchers at Google noticed that neural networks are surprisingly tolerant of noisy decimals (low precision), but they **hate** narrow dynamic ranges (overflowing/underflowing gradients).
    
- **The Genius Trick:** Look at the diagram again—**BF16 has the exact same 8-bit exponent as FP32**, simply chopping off the last 16 bits of FP32's mantissa.
    
    - Because it keeps all 8 exponent bits, **BF16 can represent the exact same massive range of huge and tiny numbers as FP32** ($\pm 3.4 \times 10^{38}$).
        
    - It never overflows at 65,504 like FP16 does, eliminating the need for finicky loss-scaling tricks. You get the stability of 32-bit training at the 2-byte DRAM footprint and Tensor Core speed of 16-bit math.
        

## Summary Comparison Table (Plus Modern Quantization Formats)

Beyond FP32, FP16, and BF16, modern HPC/AI systems also use **TF32**, **FP8**, and **INT8/INT4** to squeeze even more performance out of GPU DRAM:

|**Format**|**Full Name**|**Total Bits (DRAM Size)**|**Sign**|**Exponent (Range)**|**Mantissa (Precision)**|**Max Value**|**Primary Use Case in AI / HPC**|
|---|---|---|---|---|---|---|---|
|**FP64**|Double Precision Float|64 bits (8 Bytes)|1|11 bits|52 bits|$\approx 1.8 \times 10^{308}$|Weather simulation, molecular physics, nuclear modeling|
|**FP32**|Single Precision Float|32 bits (4 Bytes)|1|8 bits|23 bits|$\approx 3.4 \times 10^{38}$|Optimizer states, master weights, traditional graphics|
|**TF32**|TensorFloat-32 (NVIDIA)|19 bits (in registers)|1|8 bits (FP32)|10 bits (FP16)|$\approx 3.4 \times 10^{38}$|Internal GPU math modes for drop-in FP32 acceleration|
|**BF16**|**Brain Floating Point**|**16 bits (2 Bytes)**|**1**|**8 bits**|**7 bits**|**$\approx 3.4 \times 10^{38}$**|**Gold standard for LLM pre-training, fine-tuning, and inference**|
|**FP16**|**Half Precision Float**|**16 bits (2 Bytes)**|**1**|**5 bits**|**10 bits**|**$65,504$**|Older GPUs (Volta/Turing) or inference where precision > range|
|**FP8**|8-Bit Float (E4M3 / E5M2)|8 bits (1 Byte)|1|4 or 5 bits|3 or 2 bits|$448$ or $57,344$|Hopper/Blackwell high-throughput LLM inference & training|
|**INT8 / INT4**|8-Bit / 4-Bit Integer|8 or 4 bits (1 or 0.5 B)|1|0 (Whole numbers)|7 or 3 bits|$127$ or $7$|Post-training quantization (AWQ, GPTQ) to fit models in small DRAM|

### Concrete Example: How Format Choice Impacts GPU DRAM

Suppose you are serving or training a **70-Billion Parameter LLM** (like Llama-3-70B) on a compute node:

- In **FP32** (4 bytes/param): $70\text{B} \times 4 = \mathbf{280\text{ GB}}$ of GPU DRAM required (needs 4x 80GB H100 GPUs just to load weights).
    
- In **BF16 / FP16** (2 bytes/param): $70\text{B} \times 2 = \mathbf{140\text{ GB}}$ of GPU DRAM required (fits easily across 2x 80GB H100 GPUs, with room left over for the KV-cache).
    
- In **FP8 / INT8** (1 byte/param): $70\text{B} \times 1 = \mathbf{70\text{ GB}}$ of GPU DRAM required (fits on a **single** 80GB H100 GPU)


**`BF16` vs. `FP16` (Same 16-bit size, different budget):**

- Both take up **exactly 16 bits (2 bytes)** of memory! Neither is 32 bits.
    
- The difference is how they spend their 16 bits: **`FP16`** spends only 5 bits on the "size of the number" (Exponent), so any number bigger than `65,504` crashes to `Infinity`. **`BF16`** steals 3 bits from the decimal points and gives them to the Exponent (8 bits total, matching `FP32`), so it can hold astronomical numbers up to $3.4 \times 10^{38}$ without ever crashing.