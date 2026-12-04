# How many users can one GPU serve? Capacity planning for LLM inference

IIT Bombay HPC capstone. We measure, explain and predict the capacity of an LLM inference server:
vLLM serving Qwen2.5-1.5B-Instruct on an NVIDIA T4. The output is a capacity table under explicit
latency SLOs, a first-principles explanation of the bottleneck, and a calibrated simulator that
predicts capacity for unseen workloads.

## Headline results so far (smoke-test data, 15 Nov 2026)

| | |
|---|---|
| Capacity, unique 1,400-token documents | **~3–7 users** per T4 (p95 ≤ 5–10 s); memory alone would allow ~210 |
| Bottleneck | Prefill: ~2.2k prompt tokens/s at saturation; attention ≈ 56% of a 1,400-token prefill |
| Prefix caching, repeated document | **1.9–5.7×** throughput, ~10× lower TTFT, 5× lower per-token time at 32 users |
| First-principles KV sizing | within **0.05%** of vLLM's reported KV capacity |
| Simulator on held-out runs | **4–15%** median throughput error, 4–12% p50 latency error |

All numbers regenerate from raw data with `bash scripts/rebuild_all.sh` (analysis scripts in order, then the PDF).

## Layout

```
capbench/            library
  specs.py           model/GPU constants, KV formula, roofline bounds (first principles)
  workloads.py       token-controlled prompts, prefix reuse ratio, fixed output length, salts
  loadgen.py         async load generator: closed/open loop, per-request JSONL, telemetry
  telemetry.py       nvidia-smi time series (clocks, power, throttle), vLLM /metrics scraper
  stats.py           steady-state windows, bootstrap and Student-t CIs, goodput, Welch tests
  slo.py             SLO definitions and capacity-under-SLO interpolation
  simulator.py       iteration-level continuous-batching simulator (per-iteration roofline cost)
  model.py           calibration, held-out validation, operational-analysis bounds
  legacy.py          ingest of the 15 Nov smoke test (CSVs + vLLM engine logs)
servers/
  hf_baseline_server.py   hand-written HF server: serial or static batching (the weak baselines)
scripts/
  run_matrix.py           runs configs/experiments.json: fresh server per repeat, shuffled, resumable
  analyze_runs.py         repeats -> CIs, capacity tables, significance tests, figures
  make_report_assets.py   every report figure and table from raw data
  capacity_calculator.py  memory ceiling vs latency ceiling for any workload
  profile_kernels.py      kernel-time breakdown (micro-benchmark or vLLM trace)
  quality_check.py        perplexity + answer drift for the quantisation ablation
configs/experiments.json  13 experiments with question and hypothesis, ~11 GPU-hours
PROTOCOL.md               pre-registered hypotheses, SLOs, definitions, threats to validity
JOURNAL.md                dated experiment journal, mistakes included
kaggle/RUNBOOK.md         session-by-session Kaggle instructions
report/                   LaTeX report (official section structure)
slides/                   7-minute talk outline and viva preparation
results/                  figures, tables, calibration, runs (generated)
tests/                    pytest suite incl. a fake OpenAI server (no GPU needed)
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 12 tests, ~20 s, no GPU
python scripts/make_report_assets.py           # figures + tables from the smoke-test data
python scripts/capacity_calculator.py --prompt-tokens 1400 --output-tokens 100 --slo "p95<=10s"
```

On Kaggle (T4), see [kaggle/RUNBOOK.md](kaggle/RUNBOOK.md):
```bash
pip install vllm==0.33.0
python scripts/run_matrix.py configs/experiments.json --only E0_repro E1_calib_prefill
python scripts/analyze_runs.py
```

## Course rubric map

| Rubric item (official guidelines) | Where |
|---|---|
| Project objective | PROTOCOL.md §1, report §1 |
| Starting point / baseline | HF serial and static servers (E2), smoke test, report §2 |
| Hardware specifications | `results/tables/t1_hardware_software`, every run's `manifest.json`, report §3 |
| Approaches attempted | 13 experiments in `configs/experiments.json`, JOURNAL.md, report §4 |
| Performance analysis (pre, methodology, post) | roofline, queueing bounds, simulator, profiling; report §5 |
| Results and observations | `results/`, report §6 |
| Conclusion | report §7 |
| Codebase | this folder; one command per step; tests |

## Viva preparation

`viva/VIVA_GUIDE.md` teaches the project for the presentation and viva (concepts, method, results, a question bank with model answers, numbers to memorise). `viva/TUTOR.md` is a brief for a coding agent to teach, quiz and run mock vivas from this repository's files. `viva/roofline_batching.html` is an interactive roofline and batching demo for the T4 (open it in a browser).
