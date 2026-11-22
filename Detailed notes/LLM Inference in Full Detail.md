## 1. What is LLM Inference in Full Detail?

**Training** is like writing a textbook by reading the entire internet and adjusting billions of neural weights via backpropagation (forward pass + backward pass + optimizer step).

**Inference** is **forward-pass-only execution in production**: the weights are frozen, and the model uses them to answer live user requests. Unlike traditional ML models (like ResNet or XGBoost) that take 1 input and return 1 fixed output in a single pass, **LLM Inference is an autoregressive loop** split into **4 distinct stages**:

1. **Tokenization (Host CPU):** Converts raw text (`"What is SLURM?"`) into integer token IDs (`[3923, 374, 1284, ...]`).
    
2. **Prefill / Prompt Processing (GPU Compute-Bound):**
    
    - The entire input sequence of length `ISL` enters the Transformer stack in parallel.
        
    - Every layer computes Query ($Q$), Key ($K$), and Value ($V$) matrices, runs Masked Self-Attention (`cuBLAS` / FlashAttention), passes through the Feed-Forward Network (MLP), and populates the initial **KV-Cache** in GPU DRAM.
        
    - **Output:** Produces the probability distribution (logits) for the **1st generated token** (**TTFT** ends here).
        
3. **Decode / Token Generation (GPU Memory-Bandwidth-Bound):**
    
    - Runs in a `while` loop until the model emits an `<EOS>` (End-of-Sequence) token or hits `max_tokens`.
        
    - At step $t$, **only the single newly generated token** enters the model. It computes its own $q_t, k_t, v_t$, appends $k_t, v_t$ to the KV-Cache, reads _all_ previous $K$ and $V$ vectors from GPU DRAM, computes attention against them, and predicts token $t+1$ (**TPOT / ITL** measures each iteration of this loop).
        
4. **Detokenization & Streaming (Host CPU):** Converts each output token ID back into UTF-8 text and streams it over Server-Sent Events (SSE) to the user.
    

## 2. The KV-Cache in Full Mathematical & Systems Detail

In a Transformer's Self-Attention layer, every word looks backward at all earlier words to understand context using the formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q \cdot K^T}{\sqrt{d_k}}\right) \cdot V$$

### Why Naive Generation Recomputes Everything ($O(N^2)$ Waste)

Suppose the prompt has 4 tokens (`[t1, t2, t3, t4]`) and we are now generating the 5th token (`t5`).

- Because of **Causal Masking** (a word cannot look into the future), the Key ($K$) and Value ($V$) vectors of `t1, t2, t3, t4` **never change** when `t5` is added! Only `t5` needs to ask a new Query ($q_5$) against all 5 Keys (`[k1, k2, k3, k4, k5]`).
    
- Without caching, at step 5 we throw away `k1..k4` and `v1..v4` and recompute them from scratch.
    ![[Pasted image 20261122142652.png]]
    Matrix-Matrix Prefill vs. Vector-Matrix Decode with KV-Cache. Source: Medium

Look at the blue vs. purple blocks in the diagram above:

- **Top (Prefill):** `Queries` (`4 x 64`), `Keys_Transpose` (`64 x 4`), and `Values` (`4 x 64`) are all full blue matrices—computed fresh and written down into purple **Cache memory**.
    
- **Bottom (Decode Step N):** `Queries` shrinks to a **single blue row (`1 x 64`)**! To compute `Results` (`1 x 64`), the GPU reads the **4 purple cached columns** (`Cached part K` and `Cached part V`) from DRAM and appends just **1 new blue column** (`k5` and `v5`).
    
- **Complexity Drop:** Computing 1 token drops from $O(N^2)$ to $O(N)$ compute—at the cost of storing the purple $K$ and $V$ matrices in GPU DRAM!
    

### Architectural Evolution of KV-Cache (Crucial for Viva!)

1. **MHA (Multi-Head Attention — Legacy Llama-2):** Every Query head has its own private Key and Value head ($n_{\text{kv\_heads}} = n_{\text{q\_heads}} = 32$). Huge KV-Cache!
    
2. **GQA (Grouped-Query Attention — Llama-3, Qwen2.5, Mistral):** Groups 4 to 8 Query heads to share **1 single Key/Value head** ($n_{\text{kv\_heads}} = 2$ or $8$). Shrinks KV-Cache memory by **4x to 8x** with virtually zero accuracy loss.
    
3. **MLA (Multi-Head Latent Attention — DeepSeek-V2/V3):** Compresses $K$ and $V$ into a tiny low-rank latent vector before storing in DRAM, shrinking KV-Cache by **>90%**.
    

## 3. vLLM Architecture in Full Detail

**vLLM** (Virtual Large Language Model) is a high-throughput inference engine built around **PagedAttention** and **Continuous Batching**. Think of it as an **Operating System Kernel specifically built for GPU VRAM and LLM scheduling**.
![[Pasted image 20261122142753.png]]
		Internal Architecture of the vLLM Engine. Source: vLLM
Look closely at the components inside the architecture diagram above—this is the exact pipeline running when you benchmark vLLM:

### 1. Frontend & Processor (`Processor` / `Output Processor`)

- Accepts incoming async HTTP/OpenAI-API requests, runs tokenization on the **Host CPU** (so the GPU never waits on string parsing), hashes prompt chunks for **Prefix Caching**, and hands lightweight token ID lists to the **Engine Core**.
    

### 2. The Scheduler (`waiting` vs. `running` queues)

- Runs **iteration-level (continuous) scheduling** before every single GPU forward pass:
    
    - **Prefill Priority vs. Chunked Prefill:** Decides whether to admit new requests from the `waiting` queue into the `running` batch. With **Chunked Prefill**, if a user sends a massive 8,000-token prompt, vLLM slices it into 512-token chunks so it doesn't stall active Decode users!
        
    - **Preemption:** If active requests grow so long that the GPU runs out of free physical KV blocks, the Scheduler **preempts** the lowest-priority request—evicting its KV blocks (either recomputing them later or swapping them to Host CPU DRAM over PCIe)—and resumes it when memory frees up.
        

### 3. KV-Cache Manager & CPU `block_pool` (The Virtual Memory Controller)

- Notice in the middle box (**CPU**): the **KV-Cache Manager** lives in **Host CPU RAM**, not GPU VRAM!
    
- At startup, vLLM profiles the GPU, reserves a fixed pool of GPU DRAM (e.g., 90% of VRAM minus model weights), and divides it into $N$ physical blocks (`blk 1` to `blk N`, typically **16 tokens per block**).
    
- On the CPU, it maintains a `free_block_queue` and a **Block Table** (mapping each sequence's logical block numbers `[0, 1, 2]` to physical GPU block IDs `[47, 12, 809]`) plus a **Prefix Hash Table** for zero-copy shared prefixes.
    

### 4. Model Executor & Custom PagedAttention CUDA Kernels (`GPU`)

- The **Model Executor** builds a single flattened 1D tensor of tokens from all active requests in that iteration (zero `[PAD]` tokens!) plus a metadata tensor containing the **Block Tables**.
    
- During attention, vLLM calls its custom **PagedAttention CUDA/FlashAttention kernel** (written in CUDA/CUTLASS), which reads non-contiguous physical blocks directly from GPU DRAM using the Block Table pointers.
    
- **CUDA Graphs:** For Decode steps, vLLM captures the entire sequence of GPU kernel launches as a static **CUDA Graph** so the Host CPU can launch hundreds of GPU kernels with **one single CPU instruction**, eliminating Python/CPU launch overhead!
    

## 4. All Important Inference & vLLM Parameters Explained

Group these into **Sampling Parameters** (controls text creativity/length) and **Engine / Systems Parameters** (the exact knobs you will tune in your Kaggle ablations!):

### A. Request / Sampling Parameters (Per User Query)

|**Parameter**|**What It Controls**|**Impact on Capacity & Performance**|
|---|---|---|
|**`max_tokens`**|Maximum number of output tokens (`OSL`) to generate before stopping.|Directly caps worst-case Decode steps and KV-cache growth per user.|
|**`ignore_eos`**|If `True`, forces the model to keep generating until `max_tokens` even if it emits `<EOS>`.|**Crucial for benchmarking!** Guarantees deterministic `OSL` so workload lengths don't vary randomly between runs.|
|**`temperature`**|Scales logits before Softmax (`0.0` = greedy deterministic, `1.0` = creative sampling).|Negligible compute cost, but `0.0` ensures reproducible outputs across ablations.|
|**`top_p` / `top_k`**|Nucleus / top-K vocabulary filtering before sampling the next token.|Slight CPU/GPU sorting overhead on the 150,000-word vocabulary logits.|

### B. vLLM Engine & Capacity Parameters (Your Kaggle Tuning Knobs)

|**Parameter**|**Default**|**What It Does & How You Use It in Your Project**|
|---|---|---|
|**`dtype`**|`"auto"`|Precision of weights & activations. Set to **`"float16"`** on Kaggle T4 GPUs (since T4 `sm_75` lacks native fast `BF16`).|
|**`quantization`**|`None`|Weight quantization format (`"awq"`, `"gptq"`, `"fp8"`, `"marlin"`). Shrinks weights 2x–4x to free VRAM and speed up memory-bound Decode.|
|**`kv_cache_dtype`**|`"auto"`|Precision of stored KV-cache blocks (`"auto"` = FP16, or **`"fp8"`** / `"fp8_e5m2"`). Compresses KV blocks in DRAM by 2x, doubling max concurrent users!|
|**`gpu_memory_utilization`**|`0.90`|Fraction of total GPU VRAM vLLM claims at startup (`0.90` = 90% of 16 GB = 14.4 GB). Everything left after model weights becomes the **Paged KV-Cache pool**.|
|**`max_model_len`**|Model max|Maximum total context (`ISL + OSL`) allowed per request. Lowering from `32768` to `4096` shrinks activation workspace buffers and frees more KV blocks.|
|**`max_num_seqs`**|`256`|Maximum number of concurrent sequences (`B`) allowed inside a single active batch iteration.|
|**`max_num_batched_tokens`**|`2048` / `8192`|Total token budget (Prefill + Decode combined) processed in one forward pass. Controls the trade-off between **TTFT** (higher = faster prefill) and **TPOT** (lower = less decode interference).|
|**`enable_prefix_caching`**|`True` (V1)|Turns **Automatic Prefix Caching (APC)** on or off. Explicitly toggle `--no-enable-prefix-caching` vs `--enable-prefix-caching` in your Ablations!|
|**`enable_chunked_prefill`**|`True` (V1)|Splits long prompts into chunks (`max_num_batched_tokens`) so incoming prefill bursts don't stall active decode users' **TPOT**.|
|**`block_size`**|`16`|Number of tokens per physical KV-Cache page (`16` or `32`). Smaller = less internal fragmentation; larger = slightly faster contiguous memory reads.|
|**`tensor_parallel_size`**|`1`|Splits model layers/weights across `N` GPUs using **NCCL** (`2` if running a larger 7B/8B model across Kaggle's `T4 x2`!).|