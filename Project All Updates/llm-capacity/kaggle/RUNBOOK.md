# Kaggle runbook

Each session follows the same steps, so every result traces back to a command and an environment.
The full matrix is about 11 GPU-hours (`python scripts/run_matrix.py configs/experiments.json --list`
prints it); split it over four sessions as below.

## 0. Notebook settings
- Accelerator: **GPU T4 x2**. Internet: **on**. Persistence: files only.
- One person makes the official runs, on one account, so every headline number comes from the same
  hardware class. Others reproduce E0 on their own accounts to measure cross-session variance.

## 1. Setup cell (about 10 minutes; disks reset each session)
```python
!nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv
!pip install -q vllm==0.33.0
# Code: upload this folder as a Kaggle dataset named "llm-capacity" (or git clone your repo).
!cp -r /kaggle/input/llm-capacity /kaggle/working/llm-capacity
%cd /kaggle/working/llm-capacity
!python -m pytest -q tests          # harness self-test, no GPU needed, ~20 s
!pip freeze > results/requirements_frozen_$(date +%Y%m%d).txt
```

## 2. Run a slice of the matrix in the background
Run it detached with `start_new_session=True`, so interrupting a cell never kills a run. The
runner resumes: if the session dies, re-run the same cell and finished runs are skipped.
```python
import subprocess
only = "E0_repro E1_calib_prefill E1_calib_decode E2_baseline_ladder"   # session 1
p = subprocess.Popen(f"python scripts/run_matrix.py configs/experiments.json --only {only} > matrix.log 2>&1",
                     shell=True, start_new_session=True)
```
```python
!tail -5 matrix.log; tail -3 results/RUNLOG.csv
```

| Session | Experiments | GPU-h |
|---|---|---|
| 1 | E0_repro, E1_calib_prefill, E1_calib_decode, E2_baseline_ladder | 2.9 |
| 2 | E3_prefix_reuse, E4_chunked_prefill, E7_cuda_graphs | 3.6 |
| 3 | E5_max_num_seqs, E6_quantisation (+ quality check), E8_open_loop | 3.1 |
| 4 | E9_model_size, E10_kv_dtype, E11_two_gpus, profiling | 1.5 + profiling |

## 3. Quality check for E6 (session 3, with a server running)
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 2048 --port 8000 &
python scripts/quality_check.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/quality_fp16.json
# stop it, then
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ --quantization awq --dtype half --max-model-len 2048 --port 8000 &
python scripts/quality_check.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --reference results/quality_fp16.json --out results/quality_awq.json
```

## 4. Profiling (session 4), tests hypothesis H2
```bash
# A. Standalone: kernel breakdown of one forward pass per prompt length (SDPA attention on sm_75)
python scripts/profile_kernels.py micro --lengths 256,512,1024,1536,2000 --out results/profile_micro_t4.csv
# B. Inside vLLM: torch profiler around a short load
VLLM_TORCH_PROFILER_DIR=/kaggle/working/prof vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half \
    --max-model-len 2048 --no-enable-prefix-caching --port 8000 &
curl -X POST localhost:8000/start_profile
python -m capbench.loadgen --model Qwen/Qwen2.5-1.5B-Instruct --workload doc1500-unique --levels 4 \
    --warmup-s 0 --measure-s 15 --out results/runs/E12_profile/vllm/rep0
curl -X POST localhost:8000/stop_profile
python scripts/profile_kernels.py trace /kaggle/working/prof/*.pt.trace.json* --out results/profile_vllm_t4.csv
```
If the profiler flag has changed in your vLLM version, check `vllm serve --help | grep -i profil`
and record the change in the journal.

## 5. End of every session
```python
!zip -qr /kaggle/working/results_$(date +%Y%m%d_%H%M).zip results matrix.log
```
Download the zip and unzip it into `llm-capacity/results/` locally, then:
```bash
python scripts/analyze_runs.py && python scripts/make_report_assets.py
```
Add a dated entry to `JOURNAL.md`: what ran, what surprised you, what failed.

## Cross-hardware check (laptop, optional)
The RTX 3050 Ti Laptop GPU (Ampere, sm_86, 4 GB) supports FlashAttention-2, which the T4 lacks. Running
`profile_kernels.py micro --model Qwen/Qwen2.5-0.5B-Instruct --attn sdpa` and `--attn flash_attention_2`
there tests whether the attention share falls when a fused kernel is available (H2).
