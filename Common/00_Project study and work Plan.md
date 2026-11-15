## Study plan and approach for the LLM capacity-planning project

You already have a strong base in enterprise systems, capacity thinking and performance work, so most of this is about learning the GPU and LLM vocabulary. You don’t need to master anything deeply before starting. Learn just enough, then let the project teach you the rest.

### Part 1: What to study (in priority order)

#### Must know before week 1 (about 8-10 hours total)

**1. How an LLM generates text**  
_Layman:_ The model writes one word at a time. To write word 51 it needs to “remember” words 1 to 50. That memory is the KV-cache, and it is the star of this project.

- Tokens, context window, prefill vs decode (reading your question vs writing the answer)
- Why generation is slow (one token at a time) and memory-hungry

**2. Why LLM serving is a memory problem, not just a compute problem**  
_Layman:_ A GPU is like a kitchen with a very fast chef (compute) and a small counter (memory). Most of the time the chef waits for ingredients to be fetched. Serving more users means fitting more “orders” on the counter.

- GPU memory (VRAM) budget: model weights + KV-cache + overhead
- Memory-bound vs compute-bound
- Simple sizing arithmetic: a 7B model in FP16 needs about 14 GB just for weights

**3. The metrics you will report**

- **TTFT** (time to first token), **TPOT/ITL** (time per token after that), **end-to-end latency**
- **Throughput** (tokens/sec, requests/sec), **p50/p95/p99 latency**
- **Concurrency** vs request rate, and what an SLA means for each

**4. The three optimisations you will apply**

- **Continuous batching:** instead of waiting for a full bus, passengers board the moment seats free up
- **Paged KV-cache (PagedAttention):** memory handed out in small fixed pages instead of one huge reserved block per user
- **Quantisation:** storing numbers in fewer bits (FP16 to FP8/INT4) to save memory, with some accuracy trade-off
- **Prefix caching:** reuse the stored “memory” for a system prompt shared by many users

#### Learn in weeks 1-2 (hands-on)

**5. vLLM basics:** installing it, launching the OpenAI-compatible server, key flags (max sequences, GPU memory utilisation, KV-cache dtype, prefix caching). Its documentation and the PagedAttention paper’s introduction are enough.

**6. Hugging Face Transformers `generate()`:** your baseline. Just learn to load a model and serve it behind FastAPI.

**7. Load testing:** Locust or k6, open-loop vs closed-loop load, arrival rates (Poisson and bursty), and why averages hide tail latency. Your enterprise testing experience transfers directly.

**8. Profiling tools:** `nvidia-smi` first, then PyTorch Profiler, Nsight Systems and DCGM metrics. Aim to read the output, not to master every feature.

#### Learn in weeks 3-5 (as needed)

**9. Quantisation formats:** AWQ, GPTQ, FP8, and what accuracy loss looks like (a quick perplexity or benchmark check).

**10. Modelling the capacity:** basic regression, plus the physics-style formula for KV-cache size per token:  
`2 × layers × KV heads × head dimension × bytes per value`  
This formula is the backbone of your predictive model, so make sure you can derive it.

**11. Statistics for benchmarking:** repeated runs, confidence intervals, warm-up periods, and avoiding noisy comparisons. This is where reviewers and evaluators judge rigour.

#### Optional, only if time allows

CUDA basics, FlashAttention concepts, speculative decoding, multi-GPU tensor parallelism. None of them is required for the project.

### Part 2: Suggested learning path

|When|Study|Output|
|---|---|---|
|Before week 1|LLM generation basics, KV-cache, VRAM arithmetic, metrics|A one-page “cheat sheet” each person writes|
|Week 1|vLLM quick-start, HF baseline, Locust|A working baseline and first load test|
|Weeks 2-3|Profiling tools, paged KV-cache and batching concepts|First profile screenshots and the first ablation|
|Weeks 3-5|Quantisation, prefix caching, regression modelling|Experiment matrix results and a fitted model|

**Good sources:** the vLLM documentation, the PagedAttention paper (Kwon et al.), Hugging Face’s LLM inference guides, and NVIDIA’s technical blog posts on LLM inference. Check for the latest versions, as this field moves fast.

### Part 3: How to approach the project (in plain terms)

Think of it as **a car-testing lab for AI servers**.

1. **Pick the car and the track.** Choose one model (for example a 7-8B model) and one GPU, then define 3 workload types: short chat, long document questions, and shared-prompt traffic.
2. **Drive it stock first.** Run the baseline, note when it slows down or crashes. This is your “before” picture.
3. **Look under the bonnet.** Use the profilers to find out why it struggles. Is it running out of memory, waiting on memory bandwidth, or queueing?
4. **Upgrade one part at a time.** Add batching, then paged memory, then quantisation, then prefix caching, testing after each. This ablation approach shows which upgrade gave which gain.
5. **Test many conditions.** Vary users, prompt length and quantisation, and keep every result in a tidy table.
6. **Build the calculator.** Fit a simple model that predicts “users per GPU”, then test it on configurations you did not use for fitting.
7. **Package it.** Reproducible scripts, plots and a short report so someone else can rerun everything.

### Part 4: Mistakes to avoid

- **Over-studying first.** Two weeks of reading with no experiments is the usual failure. Start a baseline in week 1.
- **Changing many things at once.** You won’t know what helped.
- **Trusting one run.** Repeat each test at least 3 times and discard warm-up.
- **Forgetting accuracy.** A quantised model that is fast but wrong is not an improvement, so run a small quality check.
- **Hardware surprises.** Confirm your GPU access and the vLLM version compatibility in the first few days.

### Part 5: Team split for studying

- **Person A:** vLLM, serving flags, quantisation
- **Person B:** load testing, metrics, profiling tools
- **Person C:** KV-cache sizing maths, statistics and the predictive model

## Free GPU options for the LLM capacity-planning project

Free GPUs are good enough to **learn and build** the project, but not to produce your **final benchmark numbers**. The plan below uses free resources for development and a few paid hours for the final runs.

### 1. Where to get free GPU time

| Option                        | What you get                                                                                                                                                                                 | Fit for this project                                                                                                                                                                                             |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Kaggle Notebooks**          | A published weekly quota of about 30 GPU-hours, with no credit card needed. Session length is documented as 12 hours for GPU notebooks, though some guides say 9, so check the current docs. | **Best free option.** The quota is predictable. As far as I know, you can also pick a 2×T4 runtime, which lets you try multi-GPU.                                                                                |
| **Google Colab (free)**       | Usually a T4 with 16 GB. Google names no GPU model and publishes no quota. Sessions cap at 12 hours and disconnect after about 90 minutes idle.                                              | Good as a backup. Availability varies.                                                                                                                                                                           |
| **Cloud signup credits**      | Google Cloud offers $300 for new users.                                                                                                                                                      | Useful for your final benchmark runs. GPU quota is often locked on new or trial accounts, so test early.                                                                                                         |
| **Your institute**            | IIT Bombay may have a GPU lab, HPC cluster or cloud credits for programme students.                                                                                                          | **Ask in week 1.** One email could solve the hardware problem.                                                                                                                                                   |
| **Your own or work machines** | Any NVIDIA GPU with 12 GB or more, or an idle office workstation.                                                                                                                            | Dedicated hardware gives you the most trustworthy benchmark numbers. [colab alternatives for cheap deep learning in 2025 +4](https://thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025) |

**Skip these:**

- **Free inference APIs** (Groq, Cerebras and similar) return tokens from a hosted model. They don’t give you a GPU to run your own code on, so you can’t tune batching, KV-cache or quantisation with them. [aimultiple](https://aimultiple.com/free-cloud-gpu)
- **Hugging Face ZeroGPU** is meant for short inference demos, not load tests. [gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- **Closed programmes:** AWS closed SageMaker Studio Lab to new signups on 30 July 2026, and Colab Pro for Education no longer accepts new signups. [thundercompute](https://thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025)[gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

### 2. What a free T4 means for your design

A T4 (16 GB, older Turing architecture) changes some details of the project.

- **Use a smaller model.** Pick a 1.5-3B model in FP16, or a 7B model in 4-bit (AWQ or GPTQ). A 7B model in FP16 won’t fit with room for KV-cache.
- **FP8 KV-cache probably won’t work well on a T4.** As far as I know, FP8 support in vLLM needs newer GPUs (Ada or Hopper). Verify this in the vLLM docs in week 1. On a T4, your quantisation story becomes **INT4 weights (AWQ/GPTQ)** and possibly an INT8 KV-cache where supported. You can still show FP8 results on a rented newer GPU.
- **Expect to give up some tools.** Notebook environments often lack Nsight Systems and root access, so rely on the PyTorch Profiler, `nvidia-smi` and vLLM’s built-in metrics. These are fine for the guidelines’ “use profiling tools” requirement.
- **Run the server and the load generator together.** Starting both in one notebook (server in the background, Locust or a simple async client in the foreground) is awkward but doable. CPU contention can distort results, so note it in the report.

### 3. Benchmarking rigour on free GPUs

Shared notebook GPUs have noisy neighbours, and you don’t control which GPU you get. For the capacity-planning model that is a real problem, because your measurements are the data.

- **Do everything exploratory on free tiers:** the baseline, scripts, load generator, vLLM flags, plot code and dry runs.
- **Do the final measurement matrix on dedicated hardware.** Rental prices are low. For example, one provider lists an RTX A6000 at $0.35/hr and an A100 80GB at $1.09/hr. Prices change often, so check live rates. A full matrix of roughly 20-30 runs fits in 10-20 GPU-hours, so the whole final phase should cost you tens of dollars, not hundreds. [thundercompute](https://thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025)
- **Record the GPU model and driver** with every result, so each number can be traced to its hardware.
- **If you only have free GPUs,** say so in the report, repeat each run 3-5 times, and report the variance. That’s honest and still gets credit.

### 4. A practical hardware plan

| Phase                                                 | Where to run                                                         | Why                                             |
| ----------------------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------- |
| Weeks 1-2: learning, baseline, first load test        | Kaggle or Colab free                                                 | Zero cost, and it’s fine for learning           |
| Weeks 3-4: ablations (batching, paging, quantisation) | Kaggle (about 30 hrs/week) plus institute or office GPU if available | Needs many short runs                           |
| Week 5: final matrix and predictive-model data        | Paid rental or credits, 1 or 2 identical machines                    | Consistent hardware makes the model trustworthy |
| Week 6: reruns for the report                         | Same machine as week 5                                               | Reproducibility                                 |

### 5. Habits that stretch free hours

- **Save work off the notebook.** Colab’s disk is temporary, so push code to Git and write results as CSV to Drive or a Kaggle dataset after every run.
- **Cache model downloads** on a Kaggle dataset or Drive so you don’t re-download on every session.
- **Test on a tiny model first** (0.5-1B) with short runs, then scale up. Don’t burn GPU hours debugging scripts.
- **Share the quota across teammates.** Three Kaggle accounts triple your weekly hours, but keep one person responsible for the final official runs.
- **Script everything** as one command that launches the server, runs the load test and saves results. Free sessions die without warning, so you’ll rerun often.

### 6. First-week checklist

1. Email your IIT Bombay coordinator or lab to ask what GPU and cloud resources students can use.
2. Each person creates Kaggle and Colab accounts (Kaggle may need phone verification, and you must enable internet in the notebook settings).
3. Get a 1B model running in vLLM on a free T4 and record its first throughput number.
4. Check whether your Google Cloud or other credits actually let you create a GPU instance.
5. Decide the final benchmark hardware by the end of week 2.