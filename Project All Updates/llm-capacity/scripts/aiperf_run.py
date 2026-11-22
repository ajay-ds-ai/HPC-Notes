#!/usr/bin/env python3
"""Run a load test with NVIDIA AIPerf instead of capbench.loadgen, with the same arguments and output.

One `aiperf profile` per level; its per-request records are converted (capbench.aiperf_adapter) into
our requests.jsonl, and our own GPU / vLLM telemetry runs alongside, so levels.csv, manifest.json,
energy, CIs, SLO capacity and plots come out exactly as for the native harness. run_matrix.py calls
this when a config says "harness": "aiperf".

    python scripts/aiperf_run.py --model Qwen/Qwen2.5-1.5B-Instruct --workload doc1500-unique \
        --levels 1,4,8 --warmup-s 10 --measure-s 45 --out results/runs/E0_aiperf/x/rep0

AIPerf lives in its own environment (its dependencies can clash with vLLM's): set AIPERF_BIN or
--aiperf-bin to its `aiperf` executable. Workload mapping (synthetic prompts, token-controlled):
  chat            ~40-token prompt + chat template; output fixed (ignore_eos)
  chat-varlen     output mean/stddev of a uniform [min, max] (AIPerf samples a normal)
  doc1500-unique  --isl 1500 (unique synthetic text per request)
  doc*-reuse100   a single shared prefix (--prompt-prefix-pool-size 1) + short unique suffix
Fractional reuse (e.g. 50%) has no AIPerf equivalent and is rejected rather than approximated.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import aiohttp
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench import aiperf_adapter, slo  # noqa: E402
from capbench.stats import load_requests, summarize_level  # noqa: E402
from capbench.telemetry import CpuSampler, GpuSampler, VllmMetricsScraper, environment_report  # noqa: E402
from capbench.workloads import STANDARD, WorkloadSpec  # noqa: E402

CHAT_ISL = 40   # synthetic question tokens before the chat template
DOC_TAIL = 40   # unique suffix after a shared document


def workload_args(spec: WorkloadSpec) -> list[str]:
    if spec.output_tokens_min:
        lo, hi = spec.output_tokens_min, spec.output_tokens
        osl = ["--osl", str((lo + hi) // 2), "--osl-stddev", f"{(hi - lo) / math.sqrt(12):.1f}"]
    else:
        osl = ["--osl", str(spec.output_tokens), "--osl-stddev", "0"]
    if spec.kind == "chat":
        return ["--isl", str(CHAT_ISL), "--isl-stddev", "0", *osl]
    if spec.kind == "doc":
        if spec.reuse == 0:
            return ["--isl", str(spec.input_tokens), "--isl-stddev", "0", *osl]
        if spec.reuse == 1:
            return ["--prompt-prefix-pool-size", "1", "--prompt-prefix-length", str(spec.input_tokens - DOC_TAIL),
                    "--isl", str(DOC_TAIL), "--isl-stddev", "0", *osl]
        raise SystemExit(f"AIPerf has no equivalent of reuse={spec.reuse}; use the native harness for it")
    raise SystemExit(f"workload kind {spec.kind!r} is not mapped to AIPerf")


def level_cmd(a, spec: WorkloadSpec, value: float, art: Path) -> list[str]:
    cmd = [a.aiperf_bin, "profile", "--model", a.model, "--url", a.base_url, "--endpoint-type", "chat", "--streaming",
           "--tokenizer", a.tokenizer or a.model, "--use-server-token-count",
           # Match our harness's request exactly: greedy decoding (AIPerf otherwise leaves vLLM's default
           # temperature 1.0, i.e. random sampling, which measured +10-20% per-token time) and no EOS stop.
           "--extra-inputs", "ignore_eos:true", "temperature:0",
           "--benchmark-duration", str(a.measure_s), "--random-seed", str(a.seed), "--ui-type", "none",
           "--export-level", "records", "--artifact-dir", str(art), *workload_args(spec)]
    if a.mode == "closed":
        cmd += ["--concurrency", str(int(value))]
    else:
        cmd += ["--request-rate", str(value), "--arrival-pattern", a.arrival]
        if a.arrival == "gamma":
            cmd += ["--arrival-smoothness", f"{1 / a.cv ** 2:.4f}"]  # gamma shape k = 1/CV^2
    if a.warmup_s > 0:
        cmd += ["--warmup-duration", str(a.warmup_s)]
    return cmd + a.aiperf_extra


async def main_async(a) -> Path:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = STANDARD[a.workload] if a.workload in STANDARD else WorkloadSpec.from_dict(json.loads(a.workload))
    if a.output_tokens:
        spec = WorkloadSpec(**{**spec.__dict__, "output_tokens": a.output_tokens})
    if a.output_tokens_min is not None:
        spec = WorkloadSpec(**{**spec.__dict__, "output_tokens_min": a.output_tokens_min})
    if a.reuse is not None:
        spec = WorkloadSpec(**{**spec.__dict__, "reuse": a.reuse})
    workload_args(spec)  # fail fast on an unmappable workload

    manifest = {"run_id": a.run_id, "argv": sys.argv, "harness": "aiperf", "workload": spec.__dict__, "mode": a.mode,
                "levels": a.levels, "warmup_s": a.warmup_s, "measure_s": a.measure_s, "arrival": a.arrival, "cv": a.cv,
                "fixed_output": not spec.output_tokens_min, "server_cmd": a.server_cmd,
                "tags": dict(t.split("=", 1) for t in a.tag), "env": environment_report(), "levels_meta": [],
                "aiperf_cmds": []}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        proc = await asyncio.create_subprocess_exec(a.aiperf_bin, "--version", stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT)
        manifest["aiperf_version"] = (await proc.communicate())[0].decode(errors="replace").strip()[-80:]
        gpu, scraper = GpuSampler(out / "gpu.csv"), VllmMetricsScraper(session, a.base_url, out / "vllm_metrics.csv")
        cpu = CpuSampler(out / "cpu.csv", a.server_pid)  # client = this wrapper + its aiperf children
        gpu.start()
        cpu.start()
        scraper.start()
        rows_all = []
        for idx, value in enumerate(float(x) for x in a.levels.split(",")):
            name, art = f"L{idx}", out / "aiperf" / f"L{idx}"
            cmd = level_cmd(a, spec, value, art)
            manifest["aiperf_cmds"].append(cmd)
            print(f"[{a.run_id}] level {name} = {value:g} ({a.mode}) via AIPerf", flush=True)
            with open(out / f"aiperf_{name}.log", "w") as log:
                p = await asyncio.create_subprocess_exec(*cmd, stdout=log, stderr=asyncio.subprocess.STDOUT)
                rc = await p.wait()
            export = aiperf_adapter.find_export(art)
            if rc != 0 or export is None:
                print(f"   AIPerf exit {rc}, export {'missing' if export is None else 'found'}; see aiperf_{name}.log")
                continue
            rows = aiperf_adapter.convert_level(export, name, value)
            rows_all += rows
            manifest["levels_meta"].append(aiperf_adapter.level_meta(rows, name, value, a.mode, a.measure_s))
            await asyncio.sleep(a.settle_s)
        await scraper.stop()
        await cpu.stop()
        await gpu.stop()
    with open(out / "requests.jsonl", "w") as fh:
        for r in rows_all:
            fh.write(json.dumps(r) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not manifest["levels_meta"]:
        raise SystemExit("no AIPerf level produced records")
    req = load_requests(out)
    levels = pd.DataFrame([summarize_level(req[req.level == m["level"]], m, slo.ALL_SLOS) for m in manifest["levels_meta"]])
    levels.insert(1, "level_value", [m["level_value"] for m in manifest["levels_meta"]])
    levels.to_csv(out / "levels.csv", index=False)
    print(levels[["level_value", "req_per_s", "ttft_p50", "ttft_p95", "lat_p50", "lat_p95", "tpot_mean_ms", "errors"]]
          .round(3).to_string(index=False))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", help="default: the model id")
    ap.add_argument("--workload", default="chat")
    ap.add_argument("--output-tokens", type=int)
    ap.add_argument("--output-tokens-min", type=int)
    ap.add_argument("--reuse", type=float)
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--arrival", choices=["poisson", "gamma", "constant"], default="poisson")
    ap.add_argument("--cv", type=float, default=2.0)
    ap.add_argument("--warmup-s", type=float, default=10.0)
    ap.add_argument("--measure-s", type=float, default=45.0)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=time.strftime("aiperf-%Y%m%d-%H%M%S"))
    ap.add_argument("--server-cmd", default="")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--server-pid", type=int)
    ap.add_argument("--aiperf-bin", default=os.environ.get("AIPERF_BIN") or shutil.which("aiperf") or "aiperf")
    ap.add_argument("--aiperf-extra", nargs=argparse.REMAINDER, default=[], help="passed to aiperf profile verbatim")
    ap.add_argument("--out", required=True)
    # Accepted for drop-in compatibility with capbench.loadgen; meaningless for AIPerf.
    for flag in ("--stagger-s", "--think-s", "--timeout", "--ready-timeout", "--warmup-requests"):
        ap.add_argument(flag, type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--reset-cache-between-levels", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--natural-eos", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None):
    return asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    main()
