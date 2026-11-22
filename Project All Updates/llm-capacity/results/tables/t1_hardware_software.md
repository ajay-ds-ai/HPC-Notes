**Hardware and software configuration (Kaggle, 15 Nov 2026)**

| Item              | Value                                                                               |
|:------------------|:------------------------------------------------------------------------------------|
| GPU               | NVIDIA Tesla T4 (Turing, sm_75), 2 per Kaggle VM, one used                          |
| GPU peak          | 65 TFLOP/s FP16 tensor, 320 GB/s GDDR6, 15 GB, 70 W TDP, 40 SMs                     |
| Driver            | 580.178.04                                                                          |
| Host              | 4 vCPU, Linux-6.18.55+-x86_64-with-glibc2.39                                        |
| Software          | Python 3.13.16, PyTorch 2.14.0+cu130, vLLM 0.33.0, Transformers 5.20.2              |
| Model             | Qwen2.5-1.5B-Instruct, FP16, 1.54 B params, 28 layers, GQA 12/2 heads               |
| Server            | max-model-len 2048, gpu-memory-utilization 0.85, chunked prefill ON, CUDA graphs ON |
| Attention backend | TRITON_ATTN (FlashAttention-2 needs sm_80+)                                         |
| KV cache          | 8.56 GiB = 320,736 tokens                                                           |
