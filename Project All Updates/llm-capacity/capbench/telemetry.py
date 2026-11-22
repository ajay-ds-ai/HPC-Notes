"""Background telemetry: GPU counters (nvidia-smi) and vLLM Prometheus metrics, as time series.

Both write CSV with absolute UNIX timestamps so they can be aligned with per-request records.
GPU clocks, power and throttle reasons are recorded because the T4 is power-capped at 70 W:
a throughput dip that coincides with a clock drop is a hardware effect, not a scheduler effect.
"""
from __future__ import annotations

import asyncio
import csv
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GPU_FIELDS = ["timestamp", "index", "utilization.gpu", "utilization.memory", "memory.used",
              "power.draw", "clocks.sm", "clocks.mem", "temperature.gpu", "clocks_throttle_reasons.active"]

# Gauges and counters that explain scheduler behaviour. Names differ slightly across vLLM versions,
# so matching is by prefix and every matching sample is kept.
VLLM_METRIC_PREFIXES = (
    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_preemptions",
    "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
    "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:request_success_total", "vllm:iteration_tokens_total",
    "router_inflight", "router_requests_total",  # servers/router.py: per-replica load balance
)


class GpuSampler:
    """Runs ``nvidia-smi --loop-ms`` as a child process; cheaper and steadier than polling."""

    def __init__(self, out_csv: Path, interval_ms: int = 500):
        self.out_csv = Path(out_csv)
        self.interval_ms = interval_ms
        self._proc = None
        self._fh = None

    @property
    def available(self) -> bool:
        return shutil.which("nvidia-smi") is not None

    def start(self):
        if not self.available:
            return
        self._fh = open(self.out_csv, "w")
        self._fh.write("unix_time," + ",".join(GPU_FIELDS) + "\n")
        self._fh.flush()
        cmd = ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits",
               f"--loop-ms={self.interval_ms}"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
        # A worker thread stamps each line with the UNIX receive time so it aligns with request logs.
        self._reader = asyncio.get_running_loop().run_in_executor(None, self._pump)

    def _pump(self):
        for line in self._proc.stdout:
            self._fh.write(f"{time.time():.3f},{line.strip()}\n")
        self._fh.flush()

    async def stop(self):
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            await asyncio.wait_for(self._reader, timeout=5)
        except asyncio.TimeoutError:
            pass
        self._fh.close()


class VllmMetricsScraper:
    def __init__(self, session, base_url: str, out_csv: Path, interval_s: float = 1.0):
        self.session = session
        self.url = base_url.rstrip("/") + "/metrics"
        self.out_csv = Path(out_csv)
        self.interval_s = interval_s
        self._task = None
        self._stop = asyncio.Event()

    async def _run(self):
        with open(self.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["unix_time", "metric", "labels", "value"])
            while not self._stop.is_set():
                t = time.time()
                try:
                    async with self.session.get(self.url, timeout=5) as r:
                        text = await r.text()
                    for name, labels, value in parse_prometheus(text):
                        if name.startswith(VLLM_METRIC_PREFIXES):
                            w.writerow([f"{t:.3f}", name, labels, value])
                    fh.flush()
                except Exception:
                    pass  # server busy or not exposing /metrics; a gap in the series is visible later
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass

    def start(self):
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        self._stop.set()
        if self._task:
            await self._task


def parse_prometheus(text: str):
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            head, value = line.rsplit(" ", 1)
            if "{" in head:
                name, labels = head.split("{", 1)
                labels = "{" + labels
            else:
                name, labels = head, ""
            yield name, labels, float(value)
        except ValueError:
            continue


def run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def environment_report() -> dict:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cpu_model": run_cmd(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]).strip(),
        "hostname": platform.node(),
    }
    if shutil.which("nvidia-smi"):
        info["gpu"] = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap,"
                               "power.limit,clocks.max.sm,clocks.max.mem", "--format=csv,noheader"])
    for mod in ("torch", "vllm", "transformers", "aiohttp"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "not installed"
    return info
