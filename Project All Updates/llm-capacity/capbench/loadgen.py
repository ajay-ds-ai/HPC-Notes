#!/usr/bin/env python3
"""Load generator for OpenAI-compatible streaming servers (vLLM, the HF baseline, llama.cpp).

Every request is logged individually (requests.jsonl); summaries are computed afterwards, so any
statistic can be recomputed without re-running the GPU. One invocation = one run = several levels.

  closed loop:  N users, each sends, waits for the full answer, thinks Z s, repeats.
                Models a fixed population (chat users). Levels are N.
  open loop:    requests arrive at rate lambda regardless of completions (Poisson, or gamma
                inter-arrivals with a chosen CV for bursty traffic). Levels are lambda in req/s.
                Exposes queueing collapse that closed loops hide (Schroeder et al., NSDI 2006).

Each level: warm-up window (discarded) -> measurement window -> drain (in-flight requests finish
and are logged, flagged phase=drain). Example:

  python -m capbench.loadgen --model Qwen/Qwen2.5-1.5B-Instruct --workload doc1500-unique \
      --mode closed --levels 1,2,4,8,16 --warmup-s 15 --measure-s 60 --out results/runs/demo
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import aiohttp
import pandas as pd

from . import slo as slo_mod
from .stats import load_requests, summarize_level
from .telemetry import CpuSampler, GpuSampler, VllmMetricsScraper, environment_report
from .workloads import STANDARD, MixFactory, RequestFactory, TokenCounter, WorkloadSpec, parse_mix


def tokenize_fn(base_url: str, model: str):
    url = base_url.rstrip("/") + "/tokenize"

    def count(text: str) -> int:
        body = json.dumps({"model": model, "prompt": text}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return int(json.loads(r.read())["count"])

    try:
        count("probe")
        return count
    except Exception:
        return None


async def one_request(session, base_url, model, messages, osl, timeout_s, fixed_output=True, priority=None) -> dict:
    payload = {
        "model": model, "messages": messages, "max_tokens": osl, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if fixed_output:
        payload.update({"ignore_eos": True, "min_tokens": osl})
    if priority is not None:  # vLLM --scheduling-policy priority: lower is served first (N9: shortest job first)
        payload["priority"] = int(priority)
    rec = {"t_send": time.time(), "ok": False, "err": "", "ttft": None, "latency": None,
           "output_tokens": 0, "prompt_tokens": None, "itl": []}
    t0 = time.perf_counter()
    last = None
    chunks = 0
    try:
        async with session.post(base_url.rstrip("/") + "/v1/chat/completions", json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            if r.status != 200:
                rec["err"] = f"HTTP {r.status}: {(await r.text())[:160]}"
                return rec
            async for raw in r.content:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    rec["output_tokens"] = obj["usage"].get("completion_tokens") or chunks
                    rec["prompt_tokens"] = obj["usage"].get("prompt_tokens")
                for ch in obj.get("choices", []):
                    if ch.get("delta", {}).get("content"):
                        now = time.perf_counter()
                        if last is None:
                            rec["ttft"] = now - t0
                        else:
                            rec["itl"].append(round(now - last, 6))
                        last = now
                        chunks += 1
    except Exception as e:  # timeout, reset, server crash (OOM) - all are findings, keep them
        rec["err"] = f"{type(e).__name__}: {str(e)[:160]}"
        return rec
    rec["latency"] = time.perf_counter() - t0
    rec["t_first"] = rec["t_send"] + (rec["ttft"] or 0)
    rec["t_end"] = rec["t_send"] + rec["latency"]
    rec["output_tokens"] = rec["output_tokens"] or chunks
    rec["ok"] = rec["ttft"] is not None
    if not rec["ok"]:
        rec["err"] = "no tokens received"
    return rec


class Level:
    def __init__(self, args, factory: RequestFactory, session, sink, level_value: float, level_idx: int):
        self.a = args
        self.factory = factory
        self.session = session
        self.sink = sink
        self.value = level_value
        self.name = f"L{level_idx}"
        self.start = time.time()
        self.w_end = self.start + args.warmup_s + args.measure_s
        self.i = 0
        self.in_flight = 0
        self.samples: list[int] = []
        self.rng = random.Random(f"{args.run_id}-{self.name}")

    def phase(self, t: float) -> str:
        if t < self.start + self.a.warmup_s:
            return "warmup"
        return "measure" if t < self.w_end else "drain"

    async def fire(self, user: int | None):
        i = self.i
        self.i += 1
        messages, tags = self.factory.build(self.name, i)
        self.in_flight += 1
        rec = await one_request(self.session, self.a.base_url, self.a.model, messages,
                                tags["max_tokens"], self.a.timeout, not self.a.natural_eos,
                                priority=tags["max_tokens"] if self.a.priority_by_length else None)
        self.in_flight -= 1
        rec.update({"level": self.name, "level_value": self.value, "i": i, "user": user,
                    "phase": self.phase(rec["t_send"]), **tags})
        self.sink(rec)

    async def sample_in_flight(self):
        while time.time() < self.w_end:
            if time.time() >= self.start + self.a.warmup_s:
                self.samples.append(self.in_flight)
            await asyncio.sleep(0.25)

    async def run_closed(self):
        n = int(self.value)

        async def user(u: int):
            await asyncio.sleep(self.rng.uniform(0, self.a.stagger_s))
            while time.time() < self.w_end:
                await self.fire(u)
                if self.a.think_s > 0:
                    await asyncio.sleep(self.rng.expovariate(1 / self.a.think_s))

        await asyncio.gather(self.sample_in_flight(), *(user(u) for u in range(n)))

    async def run_open(self):
        rate = float(self.value)
        tasks = []
        sampler = asyncio.create_task(self.sample_in_flight())
        t = time.time()
        while t < self.w_end:
            if self.a.arrival == "poisson":
                gap = self.rng.expovariate(rate)
            else:  # gamma with coefficient of variation cv: shape k = 1/cv^2, mean 1/rate
                k = 1.0 / self.a.cv**2
                gap = self.rng.gammavariate(k, 1.0 / (k * rate))
            t += gap
            await asyncio.sleep(max(0.0, t - time.time()))
            tasks.append(asyncio.create_task(self.fire(None)))
        await sampler
        await asyncio.gather(*tasks)

    def meta(self) -> dict:
        return {"level": self.name, "level_value": self.value, "mode": self.a.mode,
                "level_start": self.start, "warmup_s": self.a.warmup_s, "measure_s": self.a.measure_s,
                "in_flight_mean": sum(self.samples) / len(self.samples) if self.samples else float("nan")}


async def reset_prefix_cache(session, base_url: str) -> str:
    try:
        async with session.post(base_url.rstrip("/") + "/reset_prefix_cache", timeout=10) as r:
            return f"HTTP {r.status}"
    except Exception as e:
        return f"{type(e).__name__}"


async def wait_ready(session, base_url: str, timeout_s: int) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            async with session.get(base_url.rstrip("/") + "/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        await asyncio.sleep(2)
    return False


async def main_async(args) -> Path:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = STANDARD[args.workload] if args.workload in STANDARD else WorkloadSpec.from_dict(json.loads(args.workload))
    if args.output_tokens:
        spec = WorkloadSpec(**{**spec.__dict__, "output_tokens": args.output_tokens})
    if args.output_tokens_min is not None:
        spec = WorkloadSpec(**{**spec.__dict__, "output_tokens_min": args.output_tokens_min})
    if args.reuse is not None:
        spec = WorkloadSpec(**{**spec.__dict__, "reuse": args.reuse})

    # Default aiohttp caps a session at 100 connections, which would silently cap concurrency.
    conn = aiohttp.TCPConnector(limit=0, force_close=False)
    async with aiohttp.ClientSession(connector=conn) as session:
        if not await wait_ready(session, args.base_url, args.ready_timeout):
            sys.exit("server never became ready; keep its log, that is a result too")
        counter = TokenCounter(tokenize_fn(args.base_url, args.model))
        if args.mix:
            parts = parse_mix(args.mix)
            if args.output_tokens:  # apply the override to every class of the mix
                parts = [(WorkloadSpec(**{**s.__dict__, "output_tokens": args.output_tokens}), w) for s, w in parts]
            factory = MixFactory(parts, args.run_id, counter)
            spec = factory.spec
        else:
            factory = RequestFactory(spec, args.run_id, counter)
        manifest = {
            "run_id": args.run_id, "argv": sys.argv, "workload": spec.__dict__, "mode": args.mode,
            "levels": args.levels, "warmup_s": args.warmup_s, "measure_s": args.measure_s,
            "think_s": args.think_s, "arrival": args.arrival, "cv": args.cv,
            "fixed_output": not args.natural_eos, "server_cmd": args.server_cmd,
            "tags": dict(t.split("=", 1) for t in args.tag), "env": environment_report(), "levels_meta": [],
        }
        try:
            async with session.get(args.base_url.rstrip("/") + "/version", timeout=5) as r:
                manifest["server_version"] = (await r.text())[:200]
        except Exception:
            pass

        fh = open(out / "requests.jsonl", "w")

        def sink(rec):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

        gpu = GpuSampler(out / "gpu.csv")
        cpu = CpuSampler(out / "cpu.csv", args.server_pid)
        scraper = VllmMetricsScraper(session, args.base_url, out / "vllm_metrics.csv")
        gpu.start()
        cpu.start()
        scraper.start()

        # Warm-up requests outside any level: CUDA graphs, allocator, and (if reuse > 0) the shared
        # document's KV blocks, matching the "warm cache" assumption of the simulator.
        for i in range(args.warmup_requests):
            msgs, _ = factory.build("prewarm", i)
            await one_request(session, args.base_url, args.model, msgs, 16, args.timeout)

        for idx, value in enumerate(float(x) for x in args.levels.split(",")):
            if args.reset_cache_between_levels:
                manifest.setdefault("cache_resets", []).append(await reset_prefix_cache(session, args.base_url))
            lvl = Level(args, factory, session, sink, value, idx)
            print(f"[{args.run_id}] level {lvl.name} = {value:g} ({args.mode})", flush=True)
            await (lvl.run_closed() if args.mode == "closed" else lvl.run_open())
            manifest["levels_meta"].append(lvl.meta())
            await asyncio.sleep(args.settle_s)

        await scraper.stop()
        await cpu.stop()
        await gpu.stop()
        fh.close()
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    req = load_requests(out)
    rows = [summarize_level(req[req.level == m["level"]], m, slo_mod.ALL_SLOS) for m in manifest["levels_meta"]]
    levels = pd.DataFrame(rows)
    levels.insert(1, "level_value", [m["level_value"] for m in manifest["levels_meta"]])
    levels.to_csv(out / "levels.csv", index=False)
    cols = ["level_value", "req_per_s", "ttft_p50", "ttft_p95", "lat_p50", "lat_p95", "tpot_mean_ms", "errors"]
    print(levels[cols].round(3).to_string(index=False))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workload", default="chat", help=f"one of {sorted(STANDARD)} or a WorkloadSpec JSON")
    ap.add_argument("--mix", help="weighted workload mix, e.g. chat-varlen:0.8,doc1500-reuse50:0.2 (overrides --workload)")
    ap.add_argument("--output-tokens", type=int, help="override the workload's fixed output length")
    ap.add_argument("--output-tokens-min", type=int, help="draw output lengths uniformly from [min, --output-tokens]")
    ap.add_argument("--reuse", type=float, help="override the workload's shared-document fraction")
    ap.add_argument("--natural-eos", action="store_true", help="let the model stop at EOS (not recommended)")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--server-pid", type=int, help="server process (tree) whose CPU use cpu.csv records")
    ap.add_argument("--priority-by-length", action="store_true",
                    help="send priority = the request's answer length (oracle shortest-job-first with vLLM's priority policy)")
    ap.add_argument("--levels", default="1,2,4,8", help="users (closed) or req/s (open)")
    ap.add_argument("--arrival", choices=["poisson", "gamma"], default="poisson")
    ap.add_argument("--cv", type=float, default=2.0, help="inter-arrival CV for --arrival gamma")
    ap.add_argument("--think-s", type=float, default=0.0, help="mean exponential think time (closed)")
    ap.add_argument("--stagger-s", type=float, default=1.0, help="spread closed-loop user start times")
    ap.add_argument("--warmup-s", type=float, default=15.0)
    ap.add_argument("--measure-s", type=float, default=60.0)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--warmup-requests", type=int, default=3)
    ap.add_argument("--reset-cache-between-levels", action="store_true",
                    help="POST /reset_prefix_cache before each level (vLLM needs VLLM_SERVER_DEV_MODE=1)")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--ready-timeout", type=int, default=900)
    ap.add_argument("--run-id", default=time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--server-cmd", default="", help="exact server command, stored in the manifest")
    ap.add_argument("--tag", action="append", default=[], help="key=value labels for analysis")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
