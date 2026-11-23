#!/usr/bin/env python3
"""G5: the course's timeline diagnostic patterns (Week 12, "reading a timeline"), measured from traces.

Nsight Systems and the PyTorch profiler (Kineto) show the same timeline; Kineto needs no install and its
Chrome/Perfetto trace is parsed here into numbers instead of being read by eye:

  kernels per step     many tiny kernels        -> launch / CPU-bound pattern
  GPU busy %           union of kernel and memcpy intervals / window; idle gaps = GPU waiting on the host
  median kernel gap    microsecond gaps between kernels -> launch overhead
  host sync %          share of the window the CPU spends blocked in cuda*Synchronize -> hidden host sync

  decoder  profile our own decoder (servers/graph_decoder.py) eagerly and as CUDA-graph replay
           python scripts/timeline_patterns.py decoder --model Qwen/Qwen2.5-0.5B-Instruct --out results/local_rtx3050ti/timeline
  trace    summarise Chrome traces from elsewhere (e.g. vLLM's VLLM_TORCH_PROFILER_DIR)
           python scripts/timeline_patterns.py trace --label "vLLM 256 users" prof/*.json.gz --out results/x.csv
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "servers"))
sys.path.insert(0, str(ROOT / "scripts"))

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
SYNC_NAMES = ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize")
LAUNCH_NAMES = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cudaGraphLaunch")


def load_events(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        data = json.load(fh)
    return [e for e in data.get("traceEvents", []) if e.get("ph") == "X" and "dur" in e]


def union_length(iv: np.ndarray) -> float:
    if len(iv) == 0:
        return 0.0
    iv = iv[np.argsort(iv[:, 0])]
    total, cur_s, cur_e = 0.0, iv[0, 0], iv[0, 1]
    for s, e in iv[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + cur_e - cur_s


def patterns(events: list[dict], steps: int | None = None, label: str = "") -> dict:
    gpu = [e for e in events if e.get("cat") in GPU_CATS]
    rt = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    if not gpu:
        return {"case": label, "kernels": 0}
    iv = np.array([[e["ts"], e["ts"] + e["dur"]] for e in gpu], dtype=float)
    t0, t1 = iv[:, 0].min(), iv[:, 1].max()
    window = t1 - t0
    kern = np.array(sorted([[e["ts"], e["ts"] + e["dur"]] for e in gpu if e.get("cat") == "kernel"]), dtype=float)
    gaps = kern[1:, 0] - kern[:-1, 1] if len(kern) > 1 else np.array([0.0])
    sync = sum(e["dur"] for e in rt if e.get("name") in SYNC_NAMES and t0 <= e["ts"] <= t1)
    launches = sum(1 for e in rt if e.get("name") in LAUNCH_NAMES and t0 <= e["ts"] <= t1)
    return {"case": label, "window_ms": window / 1e3, "kernels": len(kern),
            "kernels_per_step": len(kern) / steps if steps else np.nan,
            "launch_calls_per_step": launches / steps if steps else np.nan,
            "gpu_busy_pct": 100 * union_length(iv) / window,
            "median_kernel_us": float(np.median(kern[:, 1] - kern[:, 0])),
            "median_gap_us": float(np.median(np.clip(gaps, 0, None))),
            "host_sync_pct": 100 * sync / window,
            "step_ms": window / 1e3 / steps if steps else np.nan}


def decoder(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from graph_decoder import GraphDecoder

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = tok(["Explain why decode is memory-bound."] * a.batch, return_tensors="pt", padding=True).to("cuda")
    rows, strips = [], {}
    for label, capture in (("eager (one launch per kernel)", False), ("CUDA graph replay", True)):
        dec = GraphDecoder(model, a.max_len, buckets=(a.batch,), capture=capture, lengths=(a.max_len,))
        key, logits = dec.prefill(enc.input_ids, enc.attention_mask, needed_len=a.max_len)
        t = logits.argmax(-1)
        for _ in range(5):  # warm-up outside the trace
            t = dec.decode(key, t).argmax(-1)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(a.steps):
                t = dec.decode(key, t).argmax(-1)
                t.cpu()  # what a server does every step: the sampled token must reach the host
            torch.cuda.synchronize()
        trace = out / f"trace_{'graph' if capture else 'eager'}.json"
        prof.export_chrome_trace(str(trace))
        ev = load_events(trace)
        with open(trace, "rb") as src, gzip.open(f"{trace}.gz", "wb", compresslevel=9) as dst:
            dst.write(src.read())  # kept (compressed) so the figure can be redrawn without the GPU
        trace.unlink()
        rows.append(patterns(ev, a.steps, label))
        strips[label] = ev
        del dec
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    df.to_csv(out / "timeline_patterns_decoder.csv", index=False)
    figure(strips, a.figure)


def figure(strips: dict, name: str, zoom_us: float = 2000.0):
    """A 2 ms zoom into the middle of the profiled steps: eager decoding shows a gap after every kernel
    (the CPU launching the next one); graph replay runs the same kernels back to back."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from make_report_assets import BLUE, INK2, ORANGE, save

    fig, axes = plt.subplots(len(strips), 1, figsize=(7.4, 1.0 * len(strips) + 0.7), sharex=True)
    for ax, (label, ev), color in zip(np.atleast_1d(axes), strips.items(), (ORANGE, BLUE)):
        k = sorted([(e["ts"], e["dur"]) for e in ev if e.get("cat") == "kernel"])
        mid = k[len(k) // 2][0]
        win = [(ts - mid, dur) for ts, dur in k if 0 <= ts - mid <= zoom_us]
        ax.broken_barh(win, (0, 1), color=color)
        busy = sum(min(d, zoom_us - t) for t, d in win)
        ax.set_yticks([])
        ax.set_ylabel(f"{label}\nGPU busy {100 * busy / zoom_us:.0f}%", rotation=0, ha="right", va="center",
                      fontsize=7, color=INK2)
    np.atleast_1d(axes)[-1].set(xlim=(0, zoom_us), xlabel="Time (µs), 2 ms inside a decode step: each bar is one GPU kernel")
    fig.tight_layout()
    save(fig, name)


def trace(a):
    rows = [patterns(load_events(Path(p)), a.steps, a.label or Path(p).name) for p in a.paths]
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    df.to_csv(a.out, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decoder")
    d.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    d.add_argument("--batch", type=int, default=1)
    d.add_argument("--steps", type=int, default=20)
    d.add_argument("--max-len", type=int, default=512)
    d.add_argument("--out", required=True)
    d.add_argument("--figure", default="f17_timeline_patterns")
    t = sub.add_parser("trace")
    t.add_argument("paths", nargs="+")
    t.add_argument("--label", default="")
    t.add_argument("--steps", type=int)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    decoder(a) if a.cmd == "decoder" else trace(a)


if __name__ == "__main__":
    main()
