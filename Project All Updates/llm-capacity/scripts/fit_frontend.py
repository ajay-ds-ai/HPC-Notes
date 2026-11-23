#!/usr/bin/env python3
"""F1 follow-up: fit the CPU serving front end's per-iteration cost from a served run's engine metrics.

In a served chat run, vLLM's counters give, per 10-second bin inside each level's measurement window,
the mean number of running streams n and the generated-token rate; with one token per running stream
per iteration, the observed iteration time is n / rate. The GPU-only model predicts
    t_gpu(n) = max(n * c1, t_w) + b1 * n * context
from the frozen calibration. The fit finds the front-end cost f(n) = k1 * n + k2 * n^2 such that
max(t_gpu, f) matches the observations (least squares in log time). Only chat-only runs are used, so
mixes with documents stay out of the fit and test it.

    python scripts/fit_frontend.py --runs results/local_rtx3050ti/runs/L14_planner_mix/doc0 \
        --calibration results/local_rtx3050ti/calibration_RTX3050TiLaptop.json \
        --out results/local_rtx3050ti/frontend_fit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench.model import Calibration  # noqa: E402
from make_report_assets import BLUE, INK, ORANGE, save  # noqa: E402

CHAT_CONTEXT = 56 + 136 / 2  # mean prompt + half the mean answer: average context of a decoding chat stream


def observations(run_dir: Path, bin_s: float = 10.0) -> pd.DataFrame:
    man = json.loads((run_dir / "manifest.json").read_text())
    d = pd.read_csv(run_dir / "vllm_metrics.csv")
    gen = d[d.metric == "vllm:generation_tokens_total"].groupby("unix_time").value.sum()
    run = d[d.metric == "vllm:num_requests_running"].groupby("unix_time").value.sum()
    df = pd.DataFrame({"gen": gen, "run": run}).dropna().sort_index()
    rows = []
    for m in man["levels_meta"]:
        w0 = m["level_start"] + m["warmup_s"]
        win = df[(df.index >= w0) & (df.index < w0 + m["measure_s"])]
        for _, b in win.groupby(((win.index - w0) // bin_s).astype(int)):
            if len(b) < 3:
                continue
            rate = (b.gen.iloc[-1] - b.gen.iloc[0]) / (b.index[-1] - b.index[0])
            if rate > 0 and b.run.mean() >= 1:
                rows.append({"level": m["level_value"], "n": b.run.mean(), "rate": rate, "step_s": b.run.mean() / rate})
    return pd.DataFrame(rows)


def gpu_step(cal: Calibration, n, ctx=CHAT_CONTEXT):
    n = np.asarray(n, dtype=float)
    return np.maximum(n * cal.prefill_per_token_s, cal.weight_stream_s) + cal.decode_per_ctx_token_s * n * ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="config dirs (rep* inside) of chat-only served runs")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", default="f13_frontend_fit")
    a = ap.parse_args()
    raw = json.loads(Path(a.calibration).read_text())
    cal = Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})
    obs = pd.concat([observations(r) for d in a.runs for r in sorted(Path(d).glob("rep*"))], ignore_index=True)
    n, y = obs.n.to_numpy(), obs.step_s.to_numpy()
    g = gpu_step(cal, n)

    def loss(x):
        k1, k2 = np.exp(x)
        return float(np.mean((np.log(np.maximum(g, k1 * n + k2 * n * n)) - np.log(y)) ** 2))

    best = min((minimize(loss, x0, method="Nelder-Mead") for x0 in
                [np.log([1e-4, 1e-6]), np.log([1e-5, 1e-5]), np.log([5e-4, 1e-7])]), key=lambda r: r.fun)
    k1, k2 = np.exp(best.x)
    pred = np.maximum(g, k1 * n + k2 * n * n)
    fit = {"source_runs": [str(Path(r).resolve().relative_to(ROOT)) for r in a.runs], "calibration": Path(a.calibration).name,
           "frontend_per_seq_s": k1, "frontend_per_seq2_s": k2, "n_bins": len(obs),
           "rmsle": float(np.sqrt(best.fun)), "rmsle_gpu_only": float(np.sqrt(np.mean((np.log(g) - np.log(y)) ** 2))),
           "median_abs_pct_err": float(np.median(np.abs(pred / y - 1)) * 100),
           "crossover_streams": float(next((x for x in range(1, 1025) if k1 * x + k2 * x * x > gpu_step(cal, x)), np.nan))}
    Path(a.out).write_text(json.dumps(fit, indent=2))
    print(json.dumps(fit, indent=2))

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.scatter(n, 1e3 * y, s=14, color=INK, label="served run (10 s bins)", zorder=3)
    xs = np.linspace(1, max(n.max(), 256), 200)
    ax.plot(xs, 1e3 * gpu_step(cal, xs), color=BLUE, lw=2, label="GPU-only model")
    ax.plot(xs, 1e3 * np.maximum(gpu_step(cal, xs), k1 * xs + k2 * xs * xs), color=ORANGE, lw=2,
            label="with fitted serving-path term")
    ax.set(xscale="log", yscale="log", xlabel="Running streams n", ylabel="Time per iteration (ms)",
           title="Where the GPU stops being the bottleneck")
    ax.legend(frameon=False, fontsize=7)
    save(fig, a.figure)


if __name__ == "__main__":
    main()
