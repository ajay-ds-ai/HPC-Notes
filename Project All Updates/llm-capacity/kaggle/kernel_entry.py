"""Kaggle batch-kernel entry point (pushed by kaggle/push.py; placeholders are filled there).

Runs one slice of the experiment matrix end to end on a fresh Kaggle VM and leaves everything
worth keeping under /kaggle/working (the kernel's downloadable output):
    results/            runs, RUNLOG.csv, frozen requirements, nvidia-smi snapshot
    session.log         everything this script printed
"""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path
import tarfile
import time

ONLY = "__ONLY__"          # experiment ids, space separated
MATRIX = "__MATRIX__"      # matrix file relative to the code root
VLLM_VERSION = "__VLLM__"
WORK = "/kaggle/working"
STAGE = "/kaggle/stage"    # outside /kaggle/working so code and caches are not part of the output
LOG = open(os.path.join(WORK, "session.log"), "a", buffering=1)


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def sh(cmd, cwd=None, check=False):
    say(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        LOG.write(line)
    rc = p.wait()
    say(f"exit {rc}")
    if check and rc:
        raise SystemExit(f"command failed: {cmd}")
    return rc


def locate_code():
    hits = glob.glob("/kaggle/input/**/capbench/specs.py", recursive=True)
    if hits:
        return os.path.dirname(os.path.dirname(hits[0])), os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    tars = glob.glob("/kaggle/input/**/llm-capacity-stage.tar*", recursive=True)
    if not tars:
        raise SystemExit("code dataset not found under /kaggle/input")
    os.makedirs("/kaggle/tmp_extract", exist_ok=True)
    with tarfile.open(tars[0]) as t:
        t.extractall("/kaggle/tmp_extract")
    hits = glob.glob("/kaggle/tmp_extract/**/capbench/specs.py", recursive=True)
    return os.path.dirname(os.path.dirname(hits[0])), os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))


def profile_t4(root):
    """E12: the T4 half of the H2 test. (1) The same micro-benchmark as on the laptop, with the 1.5B
    model and each SDPA kernel the T4 supports; (2) a torch-profiler trace of the vLLM server itself."""
    out = os.path.join(WORK, "results", "profile_t4")
    os.makedirs(out, exist_ok=True)
    for backend in ("auto", "efficient", "math"):
        sh(f"python scripts/profile_kernels.py micro --model Qwen/Qwen2.5-1.5B-Instruct --sdpa-backend {backend} "
           f"--lengths 256,512,1024,1536,2000 --out {out}/profile_micro_1.5B_{backend}.csv", cwd=root)
    prof_dir = "/kaggle/tmp_prof"
    os.makedirs(prof_dir, exist_ok=True)
    # vLLM >= 0.19 enables the torch profiler with --profiler-config (VLLM_TORCH_PROFILER_DIR alone is ignored).
    env = "VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=0"
    cfg = '{"profiler": "torch", "torch_profiler_dir": "%s", "torch_profiler_with_stack": false}' % prof_dir
    server = subprocess.Popen(f"{env} vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 2048 "
                              f"--no-enable-prefix-caching --port 8000 --profiler-config '{cfg}' "
                              f"> {out}/vllm_profile_server.log 2>&1",
                              shell=True, start_new_session=True)
    for _ in range(120):
        if sh("curl -s -m 3 localhost:8000/v1/models > /dev/null") == 0:
            break
        time.sleep(5)
    sh("curl -s -X POST localhost:8000/start_profile")
    sh(f"python -m capbench.loadgen --model Qwen/Qwen2.5-1.5B-Instruct --workload doc1500-unique --levels 4 "
       f"--warmup-s 0 --measure-s 15 --warmup-requests 1 --out {out}/vllm_load", cwd=root)
    sh("curl -s -X POST localhost:8000/stop_profile")
    time.sleep(20)  # the trace is written asynchronously
    sh(f"python scripts/profile_kernels.py trace $(ls {prof_dir}/*.json* | grep -v async_llm) --out {out}/profile_vllm_trace.csv", cwd=root)
    sh(f"ls -la {prof_dir}")
    os.killpg(server.pid, 9)


def quality_t4(root):
    """E6 quality guard: perplexity and greedy answers of the AWQ model against the FP16 reference
    (scripts/quality_check.py), one server at a time on GPU 0."""
    out = os.path.join(WORK, "results", "quality")
    os.makedirs(out, exist_ok=True)
    for tag, model, extra, ref in (("fp16", "Qwen/Qwen2.5-1.5B-Instruct", "", ""),
                                   ("awq", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "--quantization awq",
                                    f"--reference {out}/quality_fp16.json")):
        server = subprocess.Popen(f"CUDA_VISIBLE_DEVICES=0 vllm serve {model} {extra} --dtype half --max-model-len 2048 "
                                  f"--port 8000 > {out}/server_{tag}.log 2>&1", shell=True, start_new_session=True)
        for _ in range(120):
            if sh("curl -s -m 3 localhost:8000/v1/models > /dev/null") == 0:
                break
            time.sleep(5)
        sh(f"python scripts/quality_check.py --model {model} {ref} --out {out}/quality_{tag}.json", cwd=root)
        os.killpg(server.pid, 9)
        time.sleep(10)


def main():
    t0 = time.time()
    code_dir, stage_root = locate_code()
    say(f"code at {code_dir}")
    shutil.copytree(stage_root, STAGE, dirs_exist_ok=True)
    root = os.path.join(STAGE, os.path.basename(code_dir))
    results_link = os.path.join(root, "results")
    # Results live in /kaggle/working so they survive as kernel output even if the run is cut short.
    os.makedirs(os.path.join(WORK, "results"), exist_ok=True)
    for name in os.listdir(results_link) if os.path.isdir(results_link) else []:
        src = os.path.join(results_link, name)
        dst = os.path.join(WORK, "results", name)
        if not os.path.exists(dst):
            shutil.move(src, dst)
    shutil.rmtree(results_link, ignore_errors=True)
    os.symlink(os.path.join(WORK, "results"), results_link)

    sh("nvidia-smi; nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,clocks.max.mem --format=csv "
       f"> {WORK}/results/nvidia_smi_{time.strftime('%Y%m%d_%H%M')}.csv")
    sh(f"pip install -q vllm=={VLLM_VERSION} 2>&1 | tail -5", check=True)
    sh("python -c \"import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, "
       "'transformers', transformers.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())\"")
    sh(f"pip freeze > {WORK}/results/requirements_frozen_{time.strftime('%Y%m%d_%H%M')}.txt")
    sh("python -m pytest -q tests 2>&1 | tail -15", cwd=root)
    # GPU correctness of our own decoders on this GPU and this Transformers version (about a minute).
    sh(f"python scripts/graph_decode_check.py --model Qwen/Qwen2.5-0.5B-Instruct --max-len 1024 --steps 24 "
       f"--out {WORK}/results/graph_decode_check_t4.csv 2>&1 | grep -vE 'Loading weights' | tail -8", cwd=root)
    sh("python scripts/continuous_batching_check.py Qwen/Qwen2.5-0.5B-Instruct 2>&1 | grep -vE 'Loading weights' | tail -4",
       cwd=root)
    # NVIDIA AIPerf for harness cross-checks, in its own venv so its dependencies cannot touch vLLM's.
    # The Kaggle image's Python has no ensurepip, so `python -m venv` fails; virtualenv bundles its own pip.
    # Success is judged by the binary existing, not by the pipeline's exit status (which is tail's).
    sh("pip install -q virtualenv && python -m virtualenv -q /kaggle/aiperf_env && "
       "/kaggle/aiperf_env/bin/pip install -q aiperf 2>&1 | tail -2")
    if Path("/kaggle/aiperf_env/bin/aiperf").exists():
        os.environ["AIPERF_BIN"] = "/kaggle/aiperf_env/bin/aiperf"
        sh("/kaggle/aiperf_env/bin/aiperf --version")
    else:
        print("AIPerf unavailable: aiperf-* configs will fail", flush=True)
    # X_* are not load tests: hardware microbenchmarks run directly (G3 ceilings, G4 all-reduce alpha-beta).
    if "X_ceilings" in ONLY.split():
        sh(f"python scripts/ceilings.py --model Qwen/Qwen2.5-1.5B-Instruct --out {WORK}/results/ceilings_t4.csv", cwd=root)
    if "X_spill" in ONLY.split():  # control for the laptop's WSL sysmem-fallback finding: expect OOM, not spill
        sh(f"python scripts/spill_test.py --max-blocks 60 --out {WORK}/results/spill_test_t4.json", cwd=root)
    if "X_pcie" in ONLY.split():  # L5: PCIe bandwidth, pinned vs pageable, copy/compute overlap on the T4
        sh(f"python scripts/pcie_overlap.py --out {WORK}/results/pcie_overlap_t4.csv", cwd=root)
    if "X_attention" in ONLY.split():  # L7: IO-aware attention on the T4 (no FlashAttention on sm_75); needs X_ceilings first
        sh(f"python scripts/attention_io.py --model Qwen/Qwen2.5-1.5B-Instruct --ceilings {WORK}/results/ceilings_t4.csv "
           f"--out {WORK}/results/attention_io_t4.csv", cwd=root)
    if "X_ddp" in ONLY.split():  # M11b / M12: data-parallel training on the two T4s
        out = f"{WORK}/results/ddp_t4.jsonl"
        tr = "python -m torch.distributed.run --standalone"
        for cmd in (f"CUDA_VISIBLE_DEVICES=0 {tr} --nproc_per_node 1 learning/gpt/ddp_train.py --mode single",
                    f"CUDA_VISIBLE_DEVICES=0 {tr} --nproc_per_node 1 learning/gpt/ddp_train.py --mode single --accum 4",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 25",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 1",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 200",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 25 --accum 4",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode ddp --bucket-mb 25 --accum 4 --no-sync",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode fsdp",
                    # N4: ZeRO stages (memory per GPU vs DDP)
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode zero1 --bucket-mb 25",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode fsdp --sharding grad_op",
                    f"{tr} --nproc_per_node 2 learning/gpt/ddp_train.py --mode fsdp --wrap block"):
            sh(f"{cmd} --out {out} 2>&1 | grep -E '^\\{{|Error' | tail -3", cwd=root)
    if "X_pipe" in ONLY.split():  # N1a: GPipe by hand over the two T4s vs one GPU with the same micro-batches
        out = f"{WORK}/results/pipeline_t4.jsonl"
        tr = "python -m torch.distributed.run --standalone"
        for m in (1, 2, 4, 8, 16):
            sh(f"CUDA_VISIBLE_DEVICES=0 {tr} --nproc_per_node 1 learning/gpt/pipeline_train.py --mode single --micro {m} "
               f"--out {out} 2>&1 | grep -E '^\\{{|Error' | tail -2", cwd=root)
            sh(f"{tr} --nproc_per_node 2 learning/gpt/pipeline_train.py --mode pipe --micro {m} --out {out} "
               f"2>&1 | grep -E '^\\{{|Error' | tail -2", cwd=root)
    if "X_mfu" in ONLY.split():  # N5: the MFU playbook on one T4 (peak = the T4's measured FP16 ceiling, session 4)
        sh(f"CUDA_VISIBLE_DEVICES=0 python learning/gpt/mfu_playbook.py --peak 23.2e12 --out {WORK}/results/n5_mfu_t4.csv "
           f"2>&1 | tail -8", cwd=root)
    if "X_energy" in ONLY.split():  # N7: energy per FLOP and per byte (DRAM vs L2) on the T4
        sh("pip install -q nvidia-ml-py 2>&1 | tail -1")
        sh(f"CUDA_VISIBLE_DEVICES=0 python learning/energy/energy_per_op.py --l2-kib 512 --out {WORK}/results/n7_energy_t4.csv "
           f"2>&1 | tail -8", cwd=root)
    if "X_allreduce" in ONLY.split():
        sh("nvidia-smi topo -m")
        sh(f"python scripts/allreduce_bench.py --out {WORK}/results/allreduce_t4.csv", cwd=root)
        sh(f"NCCL_P2P_DISABLE=1 python scripts/allreduce_bench.py --port 29512 --out {WORK}/results/allreduce_t4_nop2p.csv",
           cwd=root)
    matrix_ids = " ".join(x for x in ONLY.split() if x != "E12_profile" and not x.startswith("X_"))
    if matrix_ids:
        sh(f"python scripts/run_matrix.py {MATRIX} --only {matrix_ids}", cwd=root)
    if "E12_profile" in ONLY.split():
        profile_t4(root)
    if "E6_quantisation" in ONLY.split():
        quality_t4(root)
    say(f"session finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        LOG.close()
        sys.stdout.flush()
