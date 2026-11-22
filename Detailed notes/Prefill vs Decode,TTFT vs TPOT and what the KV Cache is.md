## What happens inside the GPU when you ask an LLM a question?

Imagine you hire a brilliant human translator (the **LLM**) who has a massive 6-gigabyte dictionary (the **Model Weights**). Every time the translator writes **even a single word**, they have to flip through _every single page_ of that 6 GB dictionary.

When you send a prompt like `"Every step moves"`, the LLM does not generate the whole answer at once. It works in two completely different phases, shown in the diagram below:
![[Pasted image 20261122094738.png]]
			Prefill Phase vs. Decoding Phase with KV-Cache. Source: Towards AI

### Phase 1: The "Prefill" Phase (Reading your prompt $\rightarrow$ Measured by **TTFT**)

Look at the light-blue **Prefill Phase (Iteration 1)** on the left side of the diagram above:

- **What happens:** You hand the LLM your entire input prompt (`"Every step moves"` — say, 500 words). Because all 500 words are already known, the GPU processes all 500 words **at the exact same time in parallel** (one giant matrix-matrix multiplication).
    
- **What it produces:** It spits out the **very first generated word** (`"you"`), and it saves its "reading notes" about those 500 prompt words into GPU memory—that notebook of reading notes is called the **KV-Cache (Key-Value Cache)**.
    
- **The Metric — TTFT (Time-To-First-Token):** How long the user stares at a blank screen waiting for that very first word (`"you"`) to appear. Because the GPU is crunching 500 words at once, **Prefill is Compute-Bound** (the GPU math cores are sweating at 100%).
    

### Phase 2: The "Decode" Phase (Writing 1 word at a time $\rightarrow$ Measured by **TPOT**)

Now look at the grey **Decoding Phase (Iterations 2, 3, 4)** on the right side of the diagram:

- **What happens:** Language is sequential—the LLM cannot guess the 3rd word until it knows the 2nd word. So in **Iteration 2**, it feeds in _only_ the newly generated word `"you"`, reads its saved notes from the **KV-Cache**, and predicts `"ahead"`. Then in **Iteration 3**, it feeds `"ahead"` in to get `"."`.
    
- **Why do we need the KV-Cache?**
    
    - **Without KV-Cache:** To write word #501, the LLM would have to re-read and recalculate the math for all 500 previous words from scratch. To write word #502, it would recalculate all 501 words from scratch!
        
    - **With KV-Cache:** The LLM saves the **K (Key)** and **V (Value)** vectors of every past word in GPU DRAM (HBM). In Iteration 2, 3, and 4, it only calculates math for the **1 new token** and simply pulls the saved **KV-Cache** notes from memory!
        
- **The Metric — TPOT (Time-Per-Output-Token):** How fast each new word streams onto your screen after the first word. Because the GPU has to haul the entire 6 GB dictionary (Weights) + the KV-Cache out of slow **HBM memory** just to calculate **1 tiny word**, **Decode is strictly Memory-Bandwidth-Bound**!

**SL (Input Sequence Length)** and **OSL (Output Sequence Length)** are the two workload dimensions (how long the user's question is vs. how long the LLM's answer is), while **TTFT (Time-To-First-Token)** and **TPOT (Time-Per-Output-Token)** are the resulting latency metrics.

In simple terms: **ISL drives TTFT**, while **OSL multiplies TPOT**—and **both ISL and OSL together** quietly make TPOT slower over time because they fill up the KV-Cache!

## 1. The Exact Timeline & Master Equation

Look at the lifecycle of a single user request from the moment they hit "Send" (`Query`) to the final word:

_(Note: In NVIDIA's diagram above, **ITL (Inter-Token Latency)** is the gap between consecutive output tokens, and **TPOT** is the average ITL across the entire response.)_

This gives you the single most important capacity-planning formula for your project:

$$\text{Total End-to-End Latency (E2EL)} = \underbrace{\text{TTFT}}_{\text{Driven by ISL}} + \underbrace{(\text{OSL} - 1) \times \text{TPOT}}_{\text{Driven by OSL (and total KV-cache)}}$$

_(Why $\text{OSL} - 1$? Because the **1st** output token is already produced at the end of **TTFT**! The remaining $\text{OSL} - 1$ tokens are generated one by one during Decode.)_

## 2. How ISL (Input Sequence Length) Drives TTFT

**ISL** is the total number of tokens in the prompt sent to the model (System Prompt + RAG Context + User Question).

- **Direct Link (ISL $\rightarrow$ TTFT):** During the **Prefill** phase, the GPU must read all `ISL` tokens in parallel, compute their Query/Key/Value projections, and build the initial KV-Cache before spitting out Token #1.
    
    - **Short ISL (e.g., 100 tokens):** Small matrix multiply $\rightarrow$ **TTFT is tiny** (~30–50 ms).
        
    - **Long ISL (e.g., 4,000 tokens):** 40x more matrix math plus quadratic attention ($O(\text{ISL}^2)$) $\rightarrow$ **TTFT shoots up** (~500–1,500 ms).
        
- **How Prefix Caching Breaks This Link:** In your enterprise workload, if 3,000 tokens of a 3,200-token `ISL` are a shared corporate system prompt, **Prefix Caching** reuses the saved KV blocks. Effective compute drops from `ISL = 3,200` down to `ISL_uncached = 200`, slashing **TTFT** dramatically!
    
- **Does ISL affect OSL directly?** No—how long your question is doesn't force the model to write a longer answer (unless your prompt says _"Write a 1,000-word essay"_).
    

## 3. How OSL (Output Sequence Length) Drives Total Generation Time (and TPOT)

**OSL** is the number of tokens the LLM generates in its reply until it hits `<EOS>` or `max_tokens`.

- **Direct Link (OSL $\rightarrow$ Total Decode Time):** Because Decode generates **1 token per step**, doubling `OSL` (say, from 100 tokens to 200 tokens) directly **doubles the Decode phase duration** ($(\text{OSL} - 1) \times \text{TPOT}$).
    
- **Does OSL affect TTFT?** **Zero effect.** When the GPU is calculating Token #1 (TTFT), it has no idea whether the final answer will be 5 tokens long or 500 tokens long.
    

## 4. The Hidden Coupling (Crucial Viva Insight!): How _Both_ ISL and OSL Slow Down TPOT

A common beginner mistake is thinking _"TPOT is a constant number for a GPU."_ In reality, **TPOT gradually slows down as `ISL + OSL` grows**, and **long OSL steals GPU capacity from TTFT** in two ways:

1. **The Growing KV-Cache Weight (Memory Bandwidth Tax):** Remember from Module 1 that during **Decode**, to generate Token #500, the GPU has to read the **entire KV-Cache of all past tokens** from HBM/DRAM.
    
    - At any step $t$ of generation, the KV-Cache size in memory is proportional to:
        
        $$\text{Active KV-Cache Tokens} = \text{ISL} + t$$
        
    - Therefore, a user with a **huge ISL** (e.g., 8,000 tokens) or a **very long OSL** (generating 2,000 tokens) forces the GPU to haul a much larger KV-Cache across the HBM memory bus on every single decode step—causing **TPOT to creep upward** (from 20 ms/token to 35+ ms/token).
        
2. **The Memory Capacity & Queuing Squeeze (Why High OSL Causes TTFT Spikes!):**
    
    - Every token in **both ISL and OSL** occupies physical blocks in **PagedAttention**.
        
    - If users generate long answers (**high OSL**), they stay inside the GPU's active batch for a long time and hold onto KV-Cache blocks.
        
    - When new requests arrive during a burst, **there are no free KV blocks left**, so the new requests sit waiting in the SLURM/vLLM queue—causing their **queueing delay (and therefore TTFT)** to spike!
        

## Summary Cheat Sheet for Your Viva & Capacity Model

| **Workload Input**        | **Primary Metric Affected**                                 | **Physical GPU Mechanism**                                                                                   | **Secondary / Indirect Effect**                                                                    |
| ------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| **ISL** _(Input Tokens)_  | **TTFT** _(Prefill Latency)_                                | More input tokens = larger parallel GEMM math ($O(\text{ISL})$ to $O(\text{ISL}^2)$) before Token 1 appears. | Increases baseline KV-Cache size, slightly raising **TPOT** for every subsequent token.            |
| **OSL** _(Output Tokens)_ | **Total Decode Time** ($(\text{OSL}-1) \times \text{TPOT}$) | Autoregressive loop runs once per output token; 2x OSL = 2x decode steps.                                    | Holds KV-Cache blocks longer, reducing max concurrency and spiking **queueing TTFT** under bursts. |