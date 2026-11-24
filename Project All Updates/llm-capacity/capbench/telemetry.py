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
    "vllm:spec_decode",  # speculative decoding: drafts, accepted tokens, per-position acceptance (M4)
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



class CpuSampler:
    """CPU use of the whole machine, the serving process tree and the load generator's tree.

    F1 found the 4-core laptop's serving front end (API server + client) saturating long before the
    GPU, so every run now records where the CPU time goes. Units are percent of ONE core (a process
    using two full cores reads 200), so the numbers compare directly with the core count.
    Needs psutil; without it the sampler is a no-op.
    """

    FIELDS = ["unix_time", "cores", "total_pct", "busiest_core_pct", "server_pct", "client_pct"]

    def __init__(self, out_csv: Path, server_pid: int | None = None, interval_s: float = 0.5):
        self.out_csv = Path(out_csv)
        self.server_pid = server_pid
        self.interval_s = interval_s
        self._stop = None
        self._thread = None

    @staticmethod
    def _tree(pid):
        import psutil
        try:
            root = psutil.Process(pid)
            return [root] + root.children(recursive=True)
        except psutil.Error:
            return []

    @staticmethod
    def _cpu_seconds(procs) -> float:
        import psutil
        total = 0.0
        for p in procs:
            try:
                t = p.cpu_times()
                total += t.user + t.system
            except psutil.Error:
                pass
        return total

    def _run(self):
        import psutil
        me = os.getpid()
        psutil.cpu_percent(percpu=True)
        with open(self.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(self.FIELDS)
            last_t = time.time()
            last = {"server": self._cpu_seconds(self._tree(self.server_pid)) if self.server_pid else 0.0,
                    "client": self._cpu_seconds(self._tree(me))}
            while not self._stop.wait(self.interval_s):
                now = time.time()
                dt = now - last_t
                cores = psutil.cpu_percent(percpu=True)
                cur = {"server": self._cpu_seconds(self._tree(self.server_pid)) if self.server_pid else 0.0,
                       "client": self._cpu_seconds(self._tree(me))}
                # Process trees change (workers start and exit); a negative delta is a departed child.
                rate = {k: max(cur[k] - last[k], 0.0) / dt * 100 for k in cur}
                w.writerow([f"{now:.3f}", len(cores), f"{sum(cores):.1f}", f"{max(cores):.1f}",
                            f"{rate['server']:.1f}" if self.server_pid else "", f"{rate['client']:.1f}"])
                fh.flush()
                last, last_t = cur, now

    def start(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            return
        import threading
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    async def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        await asyncio.get_running_loop().run_in_executor(None, self._thread.join, 5)


def level_cpu(run_dir: Path) -> "pd.DataFrame":
    """Mean CPU use per level over its measurement window (columns cpu_*), from cpu.csv."""
    import json

    import pandas as pd
    run_dir = Path(run_dir)
    c = pd.read_csv(run_dir / "cpu.csv")
    man = json.loads((run_dir / "manifest.json").read_text())
    rows = []
    for m in man["levels_meta"]:
        w0 = m["level_start"] + m["warmup_s"]
        win = c[(c.unix_time >= w0) & (c.unix_time < w0 + m["measure_s"])]
        rows.append({"level": m["level"], "cpu_cores": int(win.cores.iloc[0]) if len(win) else float("nan"),
                     "cpu_total_pct": win.total_pct.mean(), "cpu_busiest_core_pct": win.busiest_core_pct.mean(),
                     "cpu_server_pct": win.server_pct.mean(), "cpu_client_pct": win.client_pct.mean()})
    return pd.DataFrame(rows)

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
