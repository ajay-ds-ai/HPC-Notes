#!/usr/bin/env python3
"""Run an experiment matrix: for every (config, repeat) start a fresh server, load it, stop it.

    python scripts/run_matrix.py configs/experiments.json --only E3_prefix_reuse --repeats 3
    python scripts/run_matrix.py configs/experiments.json --list

Rigour built in:
  * A fresh server per (config, repeat): repeats are independent (cold allocator, empty caches).
  * Run order is shuffled with a fixed seed so slow drift (thermal, noisy neighbours) does not line
    up with one configuration.
  * Resumable: finished runs (levels.csv present) are skipped, because Kaggle sessions die.
  * Every run appends one line to results/RUNLOG.csv: time, experiment, config, repeat, command,
    output path, status. That file is the experiment journal's ground truth.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def wait_ready(url: str, proc: subprocess.Popen, timeout: int) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def stop(proc: subprocess.Popen):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    time.sleep(5)  # let the driver release GPU memory before the next server starts


def log_run(row: dict):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "RUNLOG.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def expand(matrix: dict, only: set[str] | None, repeats_override: int | None):
    defaults = matrix.get("defaults", {})
    jobs = []
    # --only accepts experiment ids, or "EXP:cfgA,cfgB" to run just those configs of an experiment.
    wanted = {}
    for item in only or []:
        exp_id, _, cfgs = item.partition(":")
        wanted.setdefault(exp_id, set()).update(c for c in cfgs.split(",") if c)
    for exp in matrix["experiments"]:
        if only and exp["id"] not in wanted:
            continue
        reps = repeats_override or exp.get("repeats", defaults.get("repeats", 3))
        for cfg in exp["configs"]:
            if only and wanted[exp["id"]] and cfg["name"] not in wanted[exp["id"]]:
                continue
            merged = {**defaults, **exp.get("common", {}), **cfg}
            for r in range(reps):
                jobs.append((exp["id"], merged, r))
    return jobs


def run_job(exp_id: str, cfg: dict, rep: int, args) -> str:
    name = cfg["name"]
    out = RESULTS / "runs" / exp_id / name / f"rep{rep}"
    if (out / "levels.csv").exists() and not args.force:
        return "skipped (done)"
    port = args.port
    url = f"http://127.0.0.1:{port}"
    server_cmd = cfg["server"].format(model=cfg["model"], port=port, **cfg.get("vars", {}))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu), **cfg.get("env", {})}
    print(f"\n=== {exp_id} / {name} / rep{rep}\n$ {server_cmd}", flush=True)
    if args.dry_run:
        return "dry-run"
    out.mkdir(parents=True, exist_ok=True)

    log = open(out / "server.log", "w")
    proc = subprocess.Popen(shlex.split(server_cmd), stdout=log, stderr=subprocess.STDOUT, env=env,
                            cwd=ROOT, start_new_session=True)
    status = "ok"
    try:
        if not wait_ready(url, proc, args.ready_timeout):
            status = "server failed to start (see server.log)"
            return status
        # The load generator: ours (default) or NVIDIA AIPerf as an independent cross-check.
        harness = cfg.get("harness", "capbench")
        entry = ["-m", "capbench.loadgen"] if harness == "capbench" else ["scripts/aiperf_run.py"]
        lg = [sys.executable, *entry, "--base-url", url, "--model", cfg["model"],
              "--out", str(out), "--run-id", f"{exp_id}-{name}-r{rep}", "--server-cmd", server_cmd,
              "--server-pid", str(proc.pid),
              "--tag", f"experiment={exp_id}", "--tag", f"config={name}", "--tag", f"repeat={rep}"]
        for k, v in cfg.get("tags", {}).items():
            lg += ["--tag", f"{k}={v}"]
        lg += shlex.split(cfg["load"])
        rc = subprocess.run(lg, cwd=ROOT).returncode
        if rc != 0:
            status = f"loadgen exit {rc}"
        if proc.poll() is not None:
            status = f"server died during run (exit {proc.returncode}; see server.log)"
    finally:
        stop(proc)
        log.close()
        log_run({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiment": exp_id,
                 "config": name, "repeat": rep, "server_cmd": server_cmd, "load": cfg["load"],
                 "out": str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out), "status": status})
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matrix")
    ap.add_argument("--only", nargs="*", help="experiment ids to run")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ready-timeout", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run finished runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--results-dir", help="write runs and RUNLOG here instead of results/ (e.g. results/local_rtx3050ti)")
    args = ap.parse_args()
    if args.results_dir:
        global RESULTS
        RESULTS = Path(args.results_dir).resolve()

    matrix = json.loads(Path(args.matrix).read_text())
    if args.list:
        for e in matrix["experiments"]:
            reps = e.get("repeats", matrix.get("defaults", {}).get("repeats", 3))
            print(f"{e['id']:<22} {len(e['configs'])} configs x {reps} reps  {e['question']}")
        return
    jobs = expand(matrix, set(args.only) if args.only else None, args.repeats)
    if not args.no_shuffle:
        random.Random(args.seed).shuffle(jobs)
    t0 = time.time()
    for k, (exp_id, cfg, rep) in enumerate(jobs, 1):
        status = run_job(exp_id, cfg, rep, args)
        print(f"[{k}/{len(jobs)}] {exp_id}/{cfg['name']}/rep{rep}: {status}  ({(time.time() - t0) / 60:.1f} min elapsed)",
              flush=True)


if __name__ == "__main__":
    main()
