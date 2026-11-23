#!/usr/bin/env python3
"""G2: MFU and MBU of the serving engine per load level (course Week 12, Topic 1: "what does fast mean").

From vLLM's own counters inside each level's measurement window (mean over repeats):
  MFU  = 2 x non-embedding params x (prompt tokens computed + tokens generated) per second / peak FLOP/s
         ("computed" = prompt tokens minus prefix-cache hits; attention FLOPs excluded, so MFU is a
         lower bound for long contexts)
  MBU  = (weight bytes x decode iterations per second + KV bytes read per second) / peak bandwidth
         iterations/s = generated tokens/s / mean running requests (one token per running stream per
         iteration); KV read per iteration = running x mean context x KV bytes per token
Both are given against the datasheet and, when scripts/ceilings.py has run on that GPU, the measured
ceiling. MFU is the prefill / compute view, MBU the decode / memory view (Databricks' MBU for inference,
PaLM's MFU for training).

    python scripts/utilisation.py     # -> results/tables/t21_utilisation.*, results/figures/f16_utilisation.*
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench.specs import GPUS, QWEN25  # noqa: E402
from make_report_assets import AQUA, BLUE, ORANGE, YELLOW, save, write_table  # noqa: E402

CASES = [  # (label, gpu, runs dir, experiment/config)
    ("T4 chat", "T4", ROOT / "results" / "runs", "E2_baseline_ladder/vllm-chat"),
    ("T4 docs, unique", "T4", ROOT / "results" / "runs", "E3_prefix_reuse/ON-reuse0"),
    ("T4 docs, 100% reuse", "T4", ROOT / "results" / "runs", "E3_prefix_reuse/ON-reuse100"),
    ("Laptop chat, penalty off", "RTX3050TiLaptop", ROOT / "results" / "local_rtx3050ti" / "runs",
     "L14d_no_penalty/doc0-nopenalty"),
]
CEILINGS = {"T4": ROOT / "results" / "ceilings_t4.csv",
            "RTX3050TiLaptop": ROOT / "results" / "local_rtx3050ti" / "ceilings_laptop.csv"}


def counter(d: pd.DataFrame, name: str) -> pd.Series:
    return d[d.metric == name].groupby("unix_time").value.sum().sort_index()


def at(s: pd.Series, t: float) -> float:
    before = s[s.index <= t]
    return float(before.iloc[-1]) if len(before) else float(s.iloc[0])


def level_rows(rep: Path, model) -> list[dict]:
    man = json.loads((rep / "manifest.json").read_text())
    lv = pd.read_csv(rep / "levels.csv").set_index("level")
    d = pd.read_csv(rep / "vllm_metrics.csv")
    prompt, gen = counter(d, "vllm:prompt_tokens_total"), counter(d, "vllm:generation_tokens_total")
    hits, run = counter(d, "vllm:prefix_cache_hits_total"), counter(d, "vllm:num_requests_running")
    rows = []
    for m in man["levels_meta"]:
        w0 = m["level_start"] + m["warmup_s"]
        w1 = w0 + m["measure_s"]
        dt = w1 - w0
        p = (at(prompt, w1) - at(prompt, w0)) / dt
        h = (at(hits, w1) - at(hits, w0)) / dt if len(hits) else 0.0
        g = (at(gen, w1) - at(gen, w0)) / dt
        n = float(run[(run.index >= w0) & (run.index < w1)].mean())
        r = lv.loc[m["level"]]
        ctx = r.prompt_tokens_mean + r.output_tokens_mean / 2
        iters = g / n if n > 0 else 0.0
        rows.append({"users": m["level_value"], "flops": 2 * model.params_non_embedding * (max(p - h, 0) + g),
                     "bytes": iters * model.weight_bytes_read_per_decode_step() + g * ctx * model.kv_bytes_per_token(),
                     "running": n})
    return rows


def main():
    out, curves = [], []
    for label, gpu, runs, path in CASES:
        reps = sorted((runs / path).glob("rep*"))
        if not reps:
            continue
        model = QWEN25[json.loads((reps[0] / "manifest.json").read_text())["tags"].get("model") or
                       ("Qwen/Qwen2.5-0.5B-Instruct" if gpu != "T4" else "Qwen/Qwen2.5-1.5B-Instruct")]
        g = GPUS[gpu]
        df = pd.DataFrame([r for rep in reps for r in level_rows(rep, model)]).groupby("users", as_index=False).mean()
        ceil = pd.read_csv(CEILINGS[gpu]) if CEILINGS[gpu].exists() else None
        peak_meas = ceil[ceil.kind == "gemm"].tflops.max() * 1e12 if ceil is not None else None
        bw_meas = ceil[ceil.kind.str.startswith("stream")].gbps.max() * 1e9 if ceil is not None else None
        df["MFU %"] = 100 * df.flops / g.peak_fp16_tensor_flops
        df["MBU %"] = 100 * df.bytes / g.mem_bw_bytes
        df["MFU % measured peak"] = 100 * df.flops / peak_meas if peak_meas else float("nan")
        df["MBU % measured peak"] = 100 * df.bytes / bw_meas if bw_meas else float("nan")
        curves.append((label, df))
        for _, r in df.iterrows():
            out.append({"Case": label, "Users": int(r.users), "Running": round(r.running, 1),
                        "Model TFLOP/s": round(r.flops / 1e12, 2), "MFU % (datasheet)": round(r["MFU %"], 1),
                        "MFU % (measured)": round(r["MFU % measured peak"], 1),
                        "Model GB/s": round(r.bytes / 1e9), "MBU % (datasheet)": round(r["MBU %"], 1),
                        "MBU % (measured)": round(r["MBU % measured peak"], 1)})
    t = pd.DataFrame(out)
    print(t.to_string(index=False))
    write_table(t, "t21_utilisation", "Model FLOPs utilisation (MFU) and model bandwidth utilisation (MBU) of the "
                "serving engine per load level, against the datasheet and the measured ceilings (NaN: not yet measured)")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for (label, df), color in zip(curves, (BLUE, ORANGE, AQUA, YELLOW)):
        axes[0].plot(df.users, df["MFU %"], marker="o", color=color, label=label)
        axes[1].plot(df.users, df["MBU %"], marker="o", color=color, label=label)
    for ax, lab in zip(axes, ("MFU, % of datasheet FP16", "MBU, % of datasheet bandwidth")):
        ax.set(xscale="log", xlabel="Concurrent users", ylabel=lab)
        ax.grid(True, color="#e4e3df", lw=0.6)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "f16_utilisation")


if __name__ == "__main__":
    main()
