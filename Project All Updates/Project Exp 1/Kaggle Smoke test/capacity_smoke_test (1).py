#!/usr/bin/env python3
"""
Capacity-planning smoke test (stdlib + requests only).

Sends streaming chat requests to an OpenAI-compatible server (vLLM, llama.cpp server, ...)
at several concurrency levels and records, per level:
  throughput (req/s, output tokens/s), TTFT and latency percentiles (p50/p95/p99),
  error count, and peak GPU memory / utilisation (sampled from nvidia-smi if available).

It also saves an environment report (GPU, driver, python, torch, vllm versions) so every
result can be traced back to the hardware it came from.

Example:
  python capacity_smoke_test.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --concurrency 1,5,10,20 --requests-per-level 20 --workload short --out run_t4.csv
"""
import argparse
import csv
import json
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

# ----------------------------------------------------------------------------------------
# Workloads: the three traffic shapes from the project abstract
# ----------------------------------------------------------------------------------------
SHARED_SYSTEM_PROMPT = (
    "You are an internal enterprise assistant for a large company. Follow company policy, "
    "answer concisely, cite the policy section when relevant, never reveal confidential data, "
    "and escalate to a human agent when unsure. " * 12  # long shared prefix (prefix-caching test)
)
SHORT_QUESTIONS = [
    "How do I reset my VPN password?",
    "What is the leave policy for new joiners?",
    "Summarise the steps to raise an IT ticket.",
    "Who approves travel requests above budget?",
    "Explain what a service-level agreement is in two lines.",
]
LONG_DOC = ("Quarterly report section. Revenue grew in three regions while costs rose in two. "
            "Headcount was flat and attrition was stable. ") * 60


def build_messages(workload: str, i: int):
    q = SHORT_QUESTIONS[i % len(SHORT_QUESTIONS)] + f" (ref {i})"
    if workload == "short":
        return [{"role": "user", "content": q}]
    if workload == "shared-prefix":
        return [{"role": "system", "content": SHARED_SYSTEM_PROMPT}, {"role": "user", "content": q}]
    if workload == "long":
        return [{"role": "user", "content": LONG_DOC + "\n\nSummarise the above in 3 bullet points. " + f"(ref {i})"}]
    if workload == "long-unique":
        rnd = random.Random(i)
        words = ["revenue", "cost", "region", "growth", "policy", "vendor", "audit", "risk", "budget", "hiring", "churn", "margin"]
        doc = " ".join(rnd.choice(words) + str(rnd.randint(0, 999)) for _ in range(350))
        return [{"role": "user", "content": doc + "\n\nSummarise the above in 3 bullet points."}]
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def percentile(values, p):
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def env_report():
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
    }
    if shutil.which("nvidia-smi"):
        info["gpu"] = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                               "--format=csv,noheader"])
    else:
        info["gpu"] = "nvidia-smi not found (CPU only?)"
    for mod in ("torch", "vllm", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "not installed"
    return info


class GpuSampler(threading.Thread):
    """Polls nvidia-smi once a second; keeps peak memory (MiB) and peak utilisation (%)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.peak_mem = 0
        self.peak_util = 0
        self.available = shutil.which("nvidia-smi") is not None

    def run(self):
        if not self.available:
            return
        while not self.stop_flag.is_set():
            out = run_cmd(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"])
            for line in out.splitlines():  # one line per GPU; keep the max
                try:
                    mem, util = [int(x.strip()) for x in line.split(",")]
                    self.peak_mem = max(self.peak_mem, mem)
                    self.peak_util = max(self.peak_util, util)
                except ValueError:
                    pass
            self.stop_flag.wait(1.0)

    def stop(self):
        self.stop_flag.set()


# ----------------------------------------------------------------------------------------
# One streaming request
# ----------------------------------------------------------------------------------------
def one_request(base_url, model, messages, max_tokens, timeout):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft, chunks, usage_tokens = None, 0, None
    try:
        with requests.post(url, json=payload, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                return {"ok": False, "err": f"HTTP {r.status_code}: {r.text[:120]}"}
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage_tokens = obj["usage"].get("completion_tokens")
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks += 1
    except Exception as e:  # network error, timeout, server crash (e.g. OOM)
        return {"ok": False, "err": f"{type(e).__name__}: {str(e)[:120]}"}
    total = time.perf_counter() - t0
    tokens = usage_tokens if usage_tokens is not None else chunks
    return {"ok": ttft is not None, "ttft": ttft, "latency": total, "tokens": tokens,
            "err": "" if ttft is not None else "no tokens received"}


# ----------------------------------------------------------------------------------------
# One concurrency level (closed loop: N workers, each sends requests back to back)
# ----------------------------------------------------------------------------------------
def run_level(args, concurrency, total_requests):
    counter = {"next": 0}
    lock = threading.Lock()
    results = []

    def worker():
        while True:
            with lock:
                i = counter["next"]
                if i >= total_requests:
                    return
                counter["next"] += 1
            res = one_request(args.base_url, args.model, build_messages(args.workload, i + getattr(args, "offset", 0)),
                              args.max_tokens, args.timeout)
            with lock:
                results.append(res)

    sampler = GpuSampler()
    sampler.start()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for _ in range(concurrency):
            ex.submit(worker)
    wall = time.perf_counter() - t0
    sampler.stop()

    ok = [r for r in results if r["ok"]]
    errors = [r["err"] for r in results if not r["ok"]]
    ttfts = [r["ttft"] for r in ok]
    lats = [r["latency"] for r in ok]
    toks = sum(r["tokens"] for r in ok)
    tpot = [(r["latency"] - r["ttft"]) / max(r["tokens"] - 1, 1) for r in ok]
    return {
        "workload": args.workload, "concurrency": concurrency, "requests": total_requests,
        "ok": len(ok), "errors": len(errors), "first_error": errors[0] if errors else "",
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 3) if wall else 0,
        "out_tokens_per_s": round(toks / wall, 2) if wall else 0,
        "ttft_p50": round(percentile(ttfts, 50), 3), "ttft_p95": round(percentile(ttfts, 95), 3),
        "ttft_p99": round(percentile(ttfts, 99), 3),
        "lat_p50": round(percentile(lats, 50), 3), "lat_p95": round(percentile(lats, 95), 3),
        "lat_p99": round(percentile(lats, 99), 3),
        "tpot_mean_ms": round(1000 * sum(tpot) / len(tpot), 1) if tpot else float("nan"),
        "peak_gpu_mem_mib": sampler.peak_mem if sampler.available else "n/a",
        "peak_gpu_util_pct": sampler.peak_util if sampler.available else "n/a",
    }


def wait_for_server(base_url, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(base_url.rstrip("/") + "/v1/models", timeout=5).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True, help="model name exactly as the server reports it")
    ap.add_argument("--concurrency", default="1,5,10,20", help="comma-separated levels")
    ap.add_argument("--requests-per-level", type=int, default=20)
    ap.add_argument("--workload", choices=["short", "shared-prefix", "long", "long-unique"], default="short")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=3, help="warm-up requests (discarded)")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    random.seed(0)
    env = env_report()
    print("Environment:", json.dumps(env, indent=2))
    with open(args.out.replace(".csv", "_env.json"), "w") as f:
        json.dump(env, f, indent=2)

    if not wait_for_server(args.base_url):
        sys.exit("Server did not become ready - save the server log, that is a finding too.")

    print(f"Warm-up ({args.warmup} requests, discarded)...")
    for i in range(args.warmup):
        one_request(args.base_url, args.model, build_messages(args.workload, i), 16, args.timeout)

    rows = []
    for c in [int(x) for x in args.concurrency.split(",")]:
        n = max(args.requests_per_level, c * 2)  # at least 2 requests per worker
        print(f"\n--- concurrency {c}, {n} requests, workload={args.workload} ---")
        args.offset = 100000 * (len(rows) + 1)  # fresh prompts for every level
        row = run_level(args, c, n)
        print(json.dumps(row))
        rows.append(row)
        time.sleep(2)  # let the server settle between levels

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {args.out} and {args.out.replace('.csv', '_env.json')}")


if __name__ == "__main__":
    main()
