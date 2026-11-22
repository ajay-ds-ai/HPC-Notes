#!/usr/bin/env python3
"""Regenerate every figure and table in the report from raw data, in one command.

    python scripts/make_report_assets.py            # -> results/figures, results/tables

Inputs: the legacy Kaggle CSVs and vLLM logs (``capbench.legacy``) and, once they exist, the
per-request runs written by ``capbench.loadgen`` under ``results/runs``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench import legacy, model, slo, specs  # noqa: E402
from capbench.simulator import simulate_closed_loop  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

# Validated categorical palette, fixed slot order (dataviz reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARKERS = ["o", "s", "^", "D", "v"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def write_table(df: pd.DataFrame, name: str, caption: str, index: bool = False, colspec: str | None = None):
    """CSV for machines, Markdown for notes, LaTeX (booktabs) for the report.

    Text columns are left-aligned and numeric ones right-aligned unless ``colspec`` overrides it."""
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=index)
    (TAB / f"{name}.md").write_text(f"**{caption}**\n\n" + df.to_markdown(index=index) + "\n")
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("~", r"$\sim$")  # noqa: E731
    if colspec is None:
        colspec = "l" * (1 if index else 0) + "".join(
            "r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = ([idx] if index else []) + list(row.values)
        lines.append(" & ".join(esc(c) for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------
def fig_throughput(df: pd.DataFrame):
    """Requests/s vs concurrency for each workload (the 'same GPU, 7x difference' result)."""
    series = [
        ("Short chat (42 tok)", df[df.run == "kaggle_t4_short"]),
        ("Shared 519-tok system prompt", df[df.run == "kaggle_t4_shared"]),
        ("Same 1,547-tok doc, cache ON", df[df.run == "kaggle_t4_long"]),
        ("Same 1,547-tok doc, cache OFF", df[df.run == "ablation_long_prefix_OFF"]),
        ("Unique 1,408-tok docs", pd.concat([df[df.run == "kaggle_t4_longunique_low"],
                                             df[df.run == "kaggle_t4_longunique2"]]).sort_values("concurrency")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for (label, d), color, mk in zip(series, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], MARKERS):
        axes[0].plot(d.concurrency, d.req_per_s, color=color, marker=mk, label=label)
        axes[1].plot(d.concurrency, d.lat_p50, color=color, marker=mk, label=label)
    axes[0].set(xscale="log", xlabel="Concurrent users (closed loop)", ylabel="Completed requests / s",
                title="Throughput")
    axes[1].set(xscale="log", yscale="log", xlabel="Concurrent users (closed loop)",
                ylabel="Median end-to-end latency (s)", title="Latency")
    for ax in axes:
        ax.set_xticks([1, 2, 5, 10, 20, 40, 80])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("One T4, five workloads: prompt length and reuse set capacity", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "f1_workload_throughput_latency")


def fig_prefix_ablation(df: pd.DataFrame, cal: model.Calibration):
    on = df[df.run == "ablation_long_prefix_ON"]
    off = df[df.run == "ablation_long_prefix_OFF"]
    sim_on = model.simulate_run(cal.engine(), on.reset_index(drop=True))
    sim_off = model.simulate_run(cal.engine(), off.reset_index(drop=True))
    n = np.linspace(1, 34, 200)
    d_off = model.prefill_service_demand(cal, 1547)
    r0_off = off[off.concurrency == off.concurrency.min()].lat_p50.iloc[0] * 0 + cal.client_overhead_s + \
        cal.prefill_time_s(1547) + 59 * (cal.weight_stream_s + cal.decode_per_ctx_token_s * 1580)
    x_b, r_b = model.asymptotic_bounds(n, d_off, r0_off)

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for d, s, color, mk, lab in [(on, sim_on, BLUE, "o", "Cache ON"), (off, sim_off, ORANGE, "s", "Cache OFF")]:
        axes[0].plot(d.concurrency, d.req_per_s, color=color, marker=mk, linestyle="none", label=f"{lab} measured")
        axes[0].plot(d.concurrency, s.req_per_s, color=color, alpha=0.8, label=f"{lab} simulated")
        axes[1].plot(d.concurrency, d.lat_p50, color=color, marker=mk, linestyle="none")
        axes[1].plot(d.concurrency, s.lat_p50, color=color, alpha=0.8)
        axes[2].plot(d.concurrency, d.ttft_p50, color=color, marker=mk, linestyle="none")
        axes[2].plot(d.concurrency, s.ttft_p50, color=color, alpha=0.8)
    axes[0].plot(n, x_b, color=INK2, linestyle="--", linewidth=1.0, label="OFF asymptotic bound")
    axes[1].plot(n, r_b, color=INK2, linestyle="--", linewidth=1.0)
    axes[0].set(xlabel="Concurrent users", ylabel="Requests / s", title="Throughput")
    axes[1].set(xlabel="Concurrent users", ylabel="p50 latency (s)", title="End-to-end latency")
    axes[2].set(xlabel="Concurrent users", ylabel="p50 TTFT (s)", title="Time to first token")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)
    fig.suptitle("Prefix caching on a repeated 1,547-token document (markers: measured; lines: model)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "f2_prefix_caching_ablation")


def fig_roofline(cal: model.Calibration):
    m, g = specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"], specs.GPUS["T4"]
    ai = np.logspace(-0.5, 4, 300)
    roof = np.minimum(g.peak_fp16_tensor_flops, ai * g.mem_bw_bytes) / 1e12
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    ax.plot(ai, roof, color=INK, linewidth=1.6)
    ax.text(3e3, g.peak_fp16_tensor_flops / 1e12 * 1.12, "65 TFLOP/s FP16 tensor peak", ha="right", color=INK2, fontsize=7)
    ax.text(0.8, 0.8 * g.mem_bw_bytes / 1e12 * 1.6, "320 GB/s", rotation=38, color=INK2, fontsize=7)
    ax.axvline(g.ridge_point, color=GRID, linewidth=1)
    ax.text(g.ridge_point * 1.08, 0.12, f"ridge {g.ridge_point:.0f} FLOP/B", color=INK2, fontsize=7)

    # Decode iterations: attainable bound vs what the calibrated model says the T4 achieves.
    ctx = 1580
    for b in (1, 4, 16, 32, 64, 128):
        a_i = specs.decode_arithmetic_intensity(m, b, ctx)
        step = cal.step_overhead_s + max(b * cal.prefill_per_token_s, cal.weight_stream_s) + b * cal.decode_per_ctx_token_s * ctx
        achieved = b * m.decode_flops_per_token(ctx) / step / 1e12
        ax.plot(a_i, achieved, marker="o", color=BLUE, linestyle="none")
        if b in (1, 128):
            ax.annotate(f"decode B={b}", (a_i, achieved), textcoords="offset points", xytext=(6, -12), fontsize=7, color=INK2)
    # Prefill linear layers in a 2,048-token chunk: intensity ~ tokens (weights reused per token).
    t = 2048
    a_pf = t * 2 * m.params_non_embedding / (2 * m.params_non_embedding + t * m.d_model * 2 * 2 * m.n_layers)
    pf_achieved = 2 * m.params_non_embedding / cal.prefill_per_token_s / 1e12
    ax.plot(a_pf, pf_achieved, marker="s", color=ORANGE, linestyle="none")
    ax.annotate(f"prefill GEMMs\n{pf_achieved:.1f} TFLOP/s ({100 * pf_achieved / 65:.0f}% of peak)",
                (a_pf, pf_achieved), textcoords="offset points", xytext=(-8, -26), ha="right", fontsize=7, color=INK2)
    # Prefill attention at 1,408 tokens.
    n = 1408
    attn_flops = 4 * m.n_layers * m.n_heads * m.head_dim * n * n / 2
    attn_time = cal.prefill_per_token_ctx_s * n * n / 2
    attn_bytes = n * m.kv_bytes_per_token() * 2  # read Q, write O approx; lower bound for a fused kernel
    ax.plot(attn_flops / attn_bytes, attn_flops / attn_time / 1e12, marker="^", color=AQUA, linestyle="none")
    ax.annotate(f"prefill attention\n{attn_flops / attn_time / 1e12:.2f} TFLOP/s", (attn_flops / attn_bytes, attn_flops / attn_time / 1e12),
                textcoords="offset points", xytext=(6, -14), fontsize=7, color=INK2)
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP / byte of DRAM traffic)",
           ylabel="Attained TFLOP/s", ylim=(0.05, 120), title="T4 roofline with calibrated operating points")
    save(fig, "f3_roofline_t4")


def fig_validation(v: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, metric, label in [(axes[0], "rps", "Requests / s"), (axes[1], "lat_p50", "p50 latency (s)")]:
        for split, color, mk in [("train", BLUE, "o"), ("holdout", ORANGE, "s")]:
            d = v[v.split == split]
            ax.plot(d[f"{metric}_meas"], d[f"{metric}_pred"], marker=mk, color=color, linestyle="none",
                    label=f"{split} ({d.run.nunique()} runs)")
        lo = min(v[f"{metric}_meas"].min(), v[f"{metric}_pred"].min()) * 0.8
        hi = max(v[f"{metric}_meas"].max(), v[f"{metric}_pred"].max()) * 1.2
        x = np.array([lo, hi])
        ax.plot(x, x, color=INK, linewidth=1)
        ax.fill_between(x, x * 0.9, x * 1.1, color=GRID, alpha=0.7, linewidth=0, label="±10%")
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel=f"Measured {label}",
               ylabel=f"Predicted {label}")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Simulator predictions vs. measurements (holdout = never used for fitting)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "f4_model_validation")


def fig_engine_timeline():
    log = legacy.parse_vllm_log(legacy.LEGACY_DIR / "vllm_cache_OFF.log")
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.8), sharex=True)
    axes[0].plot(log.t_s, log.prompt_tps, color=BLUE, marker="o", markersize=3, label="Prompt (prefill) tokens/s")
    axes[0].plot(log.t_s, log.gen_tps, color=ORANGE, marker="s", markersize=3, label="Generated (decode) tokens/s")
    axes[0].set(ylabel="Tokens / s")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].plot(log.t_s, log.running, color=AQUA, marker="^", markersize=3, label="Running")
    axes[1].plot(log.t_s, log.waiting, color=MAGENTA, marker="v", markersize=3, label="Waiting")
    axes[1].set(ylabel="Requests", xlabel="Time since first engine-stats line (s); 10 s averages")
    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle("vLLM engine log, cache OFF ablation: GPU time goes to prefill, not decode", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "f5_engine_timeline_cache_off")


def fig_prefill_breakdown(cal: model.Calibration, df: pd.DataFrame):
    isl = np.array([128, 256, 512, 1024, 1408, 1547, 2048])
    lin = np.maximum(isl * cal.prefill_per_token_s, cal.weight_stream_s)
    attn = cal.prefill_per_token_ctx_s * isl**2 / 2
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    x = np.arange(len(isl))
    ax.bar(x, lin * 1e3, width=0.6, color=BLUE, label="Linear layers (GEMM)", edgecolor="white", linewidth=1)
    ax.bar(x, attn * 1e3, bottom=lin * 1e3, width=0.6, color=ORANGE, label="Attention", edgecolor="white", linewidth=1)
    for i, (l_, a_) in enumerate(zip(lin, attn)):
        ax.text(i, (l_ + a_) * 1e3 + 28, f"{100 * a_ / (l_ + a_):.0f}%", ha="center", fontsize=7, color=INK2)
    meas = df[(df.concurrency == 1) & (df.run == "kaggle_t4_longunique_low")]
    ax.plot([list(isl).index(1408)], [(meas.ttft_p50.iloc[0] - cal.client_overhead_s - cal.step_overhead_s) * 1e3],
            marker="D", color=INK, linestyle="none", label="Measured, 1 user (calibration anchor)")
    ax.set_xticks(x, [str(i) for i in isl])
    ax.set(xlabel="Prompt length (tokens)", ylabel="Prefill GPU time (ms)",
           title="Calibrated prefill cost; labels = attention share")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "f6_prefill_breakdown")


def fig_attention_share(cal: model.Calibration):
    """H2: is the T4's attention share a property of attention, or of the kernel that runs it?
    Laptop Ampere profiles (same model family, three SDPA kernels) against the T4 calibrated model."""
    local = sorted((ROOT / "results" / "local_rtx3050ti").glob("profile_micro_*_*.csv"))
    if not local:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    labels = {"flash": "RTX 3050 Ti, FlashAttention kernel", "efficient": "RTX 3050 Ti, memory-efficient kernel",
              "math": "RTX 3050 Ti, unfused (math) attention"}
    styles = {"flash": (BLUE, "o"), "efficient": (AQUA, "^"), "math": (ORANGE, "s")}
    for path in local:
        d = pd.read_csv(path).drop_duplicates("prompt_tokens")
        b = d.sdpa_backend.iloc[0]
        color, mk = styles.get(b, (INK2, "x"))
        ax.plot(d.prompt_tokens, d.attention_op_share_pct, color=color, marker=mk, label=labels.get(b, b))
    isl = np.array([256, 512, 1024, 1408, 1547, 2000])
    lin = np.maximum(isl * cal.prefill_per_token_s, cal.weight_stream_s)
    attn = cal.prefill_per_token_ctx_s * isl**2 / 2
    ax.plot(isl, 100 * attn / (lin + attn), color=INK, linestyle="--", marker="D", markersize=4,
            label="T4 + vLLM Triton kernel (calibrated model)")
    ax.set(xlabel="Prompt length (tokens)", ylabel="Attention share of prefill GPU time (%)", ylim=(0, 100),
           title="Attention share depends on the kernel")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, "f7_attention_share_by_kernel")


def laptop_assets():
    """Second platform (RTX 3050 Ti laptop, vLLM 0.19): ladder table and cross-hardware prediction scatter."""
    lap = ROOT / "results" / "local_rtx3050ti"
    summ = ROOT / "results" / "tables" / "laptop_L2_baseline_ladder_summary.csv"
    cap = ROOT / "results" / "tables" / "laptop_L2_baseline_ladder_capacity.csv"
    if summ.exists() and cap.exists():
        d, c = pd.read_csv(summ), pd.read_csv(cap).set_index("config")
        names = {"hf-serial": "HF, serial", "hf-static16": "HF, static batch 16",
                 "hf-static16-graphs": "HF, static 16 + our CUDA graphs",
                 "hf-cb16-graphs": "HF, our continuous batching + graphs", "vllm": "vLLM 0.19"}
        rows = []
        for cfg, label in names.items():
            g = d[d.config == cfg].set_index("level_value")
            rows.append({"Server": label, "TPOT @1 (ms)": round(g.loc[1, "tpot_mean_ms"], 1),
                         "req/s @16": round(g.loc[16, "req_per_s"], 2), "TPOT @16 (ms)": round(g.loc[16, "tpot_mean_ms"], 1),
                         "TTFT p95 @16 (s)": round(g.loc[16, "ttft_p95"], 2),
                         "Users, p95<=10s": c.loc[cfg, "p95<=10s"]})
        write_table(pd.DataFrame(rows), "t11_laptop_ladder",
                    "Baseline ladder on the RTX 3050 Ti laptop (Qwen2.5-0.5B, chat with 16-256-token answers, 2 repeats)")
    val = lap / "validation_RTX3050TiLaptop.csv"
    if val.exists():
        v = pd.read_csv(val)
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
        for ax, metric, label in [(axes[0], "rps", "Requests / s"), (axes[1], "lat_p50", "p50 latency (s)")]:
            fam = np.where(v.config.str.contains("reuse"), "1,500-token documents, 4 reuse/cache settings",
                           "chat, CUDA graphs on")
            for (name, g), color, mk in zip(v.groupby(fam), [BLUE, ORANGE], ["o", "s"]):
                ax.plot(g[f"{metric}_meas"], g[f"{metric}_pred"], marker=mk, linestyle="none", color=color, label=name)
            lo = min(v[f"{metric}_meas"].min(), v[f"{metric}_pred"].min()) * 0.8
            hi = max(v[f"{metric}_meas"].max(), v[f"{metric}_pred"].max()) * 1.2
            x = np.array([lo, hi])
            ax.plot(x, x, color=INK, linewidth=1)
            ax.fill_between(x, x * 0.85, x * 1.15, color=GRID, alpha=0.7, linewidth=0, label="±15%")
            ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel=f"Measured {label}",
                   ylabel=f"Predicted {label}")
        axes[0].legend(frameon=False, fontsize=7, loc="lower right")
        fig.suptitle("Second GPU: calibrated on microbenchmarks only, predicting held-out load tests",
                     x=0.01, ha="left", color=INK)
        fig.tight_layout()
        save(fig, "f9_laptop_transfer_validation")


def energy_and_crosscheck_tables():
    """t13: energy per token and clocks (T4 smoke runs + laptop ladder); t14: native vs AIPerf cross-check."""
    from capbench import energy
    rows = []
    for label, run, platform in [("vLLM, chat", "results/runs/S0_smoke/vllm-chat/rep0", "T4"),
                                 ("HF serial, chat", "results/runs/S0_smoke/hf-serial-chat/rep0", "T4")]:
        d = ROOT / run
        if (d / "gpu.csv").exists():
            for _, e in energy.level_energy(d).iterrows():
                rows.append({"Platform": platform, "Server": label, "Users": int(e.level_value), "Power (W)": round(e.power_w, 1),
                             "SM clock (MHz)": round(e.sm_clock_mhz), "Power-capped": f"{100 * e.power_capped_share:.0f}%",
                             "J / output token": round(e.j_per_output_token, 3), "Tokens / J": round(e.output_tokens_per_j, 2)})
    lad = ROOT / "results" / "tables" / "laptop_L2_baseline_ladder_energy.csv"
    if lad.exists():
        names = {"hf-serial": "HF serial", "hf-static16": "HF static 16", "hf-static16-graphs": "HF static + our graphs",
                 "hf-cb16-graphs": "HF our continuous batching + graphs", "vllm": "vLLM"}
        d = pd.read_csv(lad)
        for cfg, label in names.items():
            g = d[(d.config == cfg) & (d.level_value == 16)]
            if len(g):
                g = g.iloc[0]
                rows.append({"Platform": "RTX 3050 Ti", "Server": label, "Users": 16, "Power (W)": round(g.power_w, 1),
                             "SM clock (MHz)": round(g.sm_clock_mhz), "Power-capped": f"{100 * g.power_capped_share:.0f}%",
                             "J / output token": round(1 / g.output_tokens_per_j, 3), "Tokens / J": round(g.output_tokens_per_j, 2)})
    if rows:
        write_table(pd.DataFrame(rows), "t13_energy", "Power, clocks and energy efficiency (active GPU only)")

    cc = ROOT / "results" / "local_rtx3050ti" / "aiperf_crosscheck"
    runs = [("Ours (capbench)", "native"), ("AIPerf, defaults", "aiperf_default"), ("AIPerf, temperature 0", "aiperf_temp0")]
    out = []
    for label, sub in runs:
        lv = cc / sub / "levels.csv"
        if not lv.exists():
            continue
        d = pd.read_csv(lv)
        r = pd.read_json(cc / sub / "requests.jsonl", lines=True)
        for _, row in d.iterrows():
            g = r[(r.level == row.level) & r.ok]
            span = g.t_end.max() - g.t_send.min()
            n_eff = len(g) / span * g.latency.mean() if span > 0 else float("nan")
            out.append({"Harness": label, "Users": int(row.level_value), "req/s": round(row.req_per_s, 2),
                        "TTFT p50 (ms)": round(1e3 * row.ttft_p50, 1), "TPOT (ms)": round(row.tpot_mean_ms, 2),
                        "p50 latency (s)": round(row.lat_p50, 3), "In flight (Little)": round(n_eff, 2)})
    if out:
        write_table(pd.DataFrame(out), "t14_harness_crosscheck",
                    "Same vLLM server, two independent load generators (laptop, Qwen2.5-0.5B, chat, 64-token answers)")


# --------------------------------------------------------------------------------------------
def tables(df: pd.DataFrame, cal: model.Calibration, v: pd.DataFrame):
    facts = legacy.parse_server_facts(legacy.LEGACY_DIR / "vllm_cache_ON.log")
    env = json.loads((legacy.LEGACY_DIR / "kaggle_t4_short_env.json").read_text())
    m, g = specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"], specs.GPUS["T4"]

    hw = pd.DataFrame([
        ("GPU", "NVIDIA Tesla T4 (Turing, sm_75), 2 per Kaggle VM, one used"),
        ("GPU peak", "65 TFLOP/s FP16 tensor, 320 GB/s GDDR6, 15 GB, 70 W TDP, 40 SMs"),
        ("Driver", env["gpu"].split(",")[2].strip()),
        ("Host", f"{env['cpu_count']} vCPU, {env['platform']}"),
        ("Software", f"Python {env['python']}, PyTorch {env['torch']}, vLLM {env['vllm']}, Transformers {env['transformers']}"),
        ("Model", f"Qwen2.5-1.5B-Instruct, FP16, {m.params_total / 1e9:.2f} B params, {m.n_layers} layers, GQA {m.n_heads}/{m.n_kv_heads} heads"),
        ("Server", "max-model-len 2048, gpu-memory-utilization 0.85, chunked prefill ON, CUDA graphs ON"),
        ("Attention backend", f"{facts.get('attention_backend')} (FlashAttention-2 needs sm_80+)"),
        ("KV cache", f"{facts.get('kv_cache_gib')} GiB = {int(facts.get('kv_cache_tokens')):,} tokens"),
    ], columns=["Item", "Value"])
    write_table(hw, "t1_hardware_software", "Hardware and software configuration (Kaggle, 15 Nov 2026)",
                colspec=r"@{}lp{0.64\columnwidth}@{}")

    kv_pred = specs.kv_cache_tokens(float(facts["kv_cache_gib"]) * specs.GiB, m)
    derived = pd.DataFrame([
        ("KV bytes per token", "2 x 28 layers x 2 KV heads x 128 x 2 B", f"{m.kv_bytes_per_token():,.0f} B", "-"),
        ("KV-cache capacity", "8.56 GiB / 28,672 B", f"{kv_pred:,} tokens", f"{int(facts['kv_cache_tokens']):,} (vLLM log)"),
        ("Weight bytes per decode step", "(non-embedding + LM head) x 2 B", f"{m.weight_bytes_read_per_decode_step() / 1e9:.2f} GB", "-"),
        ("Decode step floor (B=1)", "weights / 320 GB/s", f"{1e3 * specs.TW_FLOOR_S if hasattr(specs, 'TW_FLOOR_S') else 1e3 * m.weight_bytes_read_per_decode_step() / g.mem_bw_bytes:.1f} ms", "~20 ms TPOT (1 user)"),
        ("Decode intensity, B=1 / B=32", "FLOPs / bytes", f"{specs.decode_arithmetic_intensity(m, 1, 1580):.1f} / {specs.decode_arithmetic_intensity(m, 32, 1580):.1f} FLOP/B", f"ridge {g.ridge_point:.0f} FLOP/B"),
        ("Sequences that fit (2,048 tok)", "KV tokens / 2,048", f"{kv_pred / 2048:.0f}", f"{facts['max_concurrency_at_max_len']}x (vLLM log)"),
    ], columns=["Quantity", "Derivation", "First principles", "Observed"])
    write_table(derived, "t2_first_principles", "First-principles sizing vs. what vLLM reports")

    on = df[df.run == "ablation_long_prefix_ON"].set_index("concurrency")
    off = df[df.run == "ablation_long_prefix_OFF"].set_index("concurrency")
    abl = pd.DataFrame({
        "Users": on.index,
        "Req/s OFF": off.req_per_s.values, "Req/s ON": on.req_per_s.values,
        "Gain": (on.req_per_s / off.req_per_s).round(2).astype(str).values + "x",
        "TTFT p50 OFF (s)": off.ttft_p50.values, "TTFT p50 ON (s)": on.ttft_p50.values,
        "p95 OFF (s)": off.lat_p95.values, "p95 ON (s)": on.lat_p95.values,
        "TPOT OFF (ms)": off.tpot_mean_ms.values, "TPOT ON (ms)": on.tpot_mean_ms.values,
    })
    write_table(abl, "t3_prefix_caching_ablation", "Prefix caching OFF vs ON, same 1,547-token document, 80 requests per level")

    c1_tflops = 2 * m.params_non_embedding / cal.prefill_per_token_s / 1e12
    eff_bw_kv = m.kv_bytes_per_token() / cal.decode_per_ctx_token_s / 1e9
    params = pd.DataFrame([
        ("c1", "prefill linear layers per token", f"{1e6 * cal.prefill_per_token_s:.0f} us", f"{c1_tflops:.1f} TFLOP/s = {100 * c1_tflops / 65:.0f}% of peak"),
        ("c2", "attention per token x attended token", f"{1e9 * cal.prefill_per_token_ctx_s:.0f} ns", f"{cal.prefill_per_token_ctx_s * 1408**2 / 2 / cal.prefill_time_s(1408) * 100:.0f}% of a 1,408-token prefill"),
        ("t_w", "weight-streaming floor per iteration", f"{1e3 * cal.weight_stream_s:.1f} ms", f"{100 * model.TW_FLOOR_S / cal.weight_stream_s:.0f}% of 320 GB/s"),
        ("a", "fixed per-iteration overhead", f"{1e3 * cal.step_overhead_s:.2f} ms", "not separable from t_w in these data"),
        ("b1", "decode KV read per context token", f"{1e9 * cal.decode_per_ctx_token_s:.0f} ns", f"{eff_bw_kv:.0f} GB/s effective = {100 * eff_bw_kv / 320:.0f}% of peak"),
        ("o", "client/HTTP overhead", f"{1e3 * cal.client_overhead_s:.0f} ms", "-"),
    ], columns=["Parameter", "Meaning", "Fitted value", "Physical interpretation"])
    write_table(params, "t4_calibration", f"Calibrated engine cost model (training RMSLE {cal.train_rmsle:.3f})",
                colspec=r"@{}lp{0.24\columnwidth}rp{0.30\columnwidth}@{}")

    write_table(model.error_summary(v).reset_index().rename(columns={"split": "Split", "run": "Run"}),
                "t5_validation_error", "Median absolute % error of the simulator per run")

    rows = []
    names = {"kaggle_t4_short": "Short chat", "kaggle_t4_shared": "Shared system prompt",
             "kaggle_t4_long": "Same doc, cache ON", "ablation_long_prefix_OFF": "Same doc, cache OFF",
             "ablation_long_prefix_ON": "Same doc, cache ON (ablation)",
             ("kaggle_t4_longunique_low", "kaggle_t4_longunique2"): "Unique docs"}
    for run, label in names.items():
        d = df[df.run.isin(run if isinstance(run, tuple) else (run,))]
        row = {"Workload": label, "Levels": f"{d.concurrency.min()}-{d.concurrency.max()}"}
        for s in slo.ALL_SLOS:
            row[s.name] = slo.format_capacity(*slo.capacity(d, s))
        rows.append(row)
    cap = pd.DataFrame(rows)
    write_table(cap, "t6_capacity_under_slo",
                "Users per T4 under each SLO (measured; '>=' = SLO never violated in the tested range). "
                + "; ".join(f"{s.name}: {s.describe()}" for s in slo.ALL_SLOS))

    # Memory ceiling vs latency ceiling: the central capacity-planning insight.
    kv_tokens = int(facts["kv_cache_tokens"])
    mem_vs_slo = []
    for label, isl, osl, run in [("Unique 1,408-tok docs", 1408, 100, "kaggle_t4_longunique_low"),
                                 ("Same doc, cache OFF", 1547, 60, "ablation_long_prefix_OFF"),
                                 ("Short chat", 42, 80, "kaggle_t4_short")]:
        mem_vs_slo.append({"Workload": label, "Tokens per sequence": isl + osl,
                           "KV-memory ceiling (users)": f"{kv_tokens // (isl + osl):,}",
                           "p95 <= 10 s ceiling (users)": slo.format_capacity(*slo.capacity(df[df.run == run], slo.E2E_10S))})
    # Unique docs span two runs (1-8 and 10-80 users); kaggle_t4_longunique_low alone covers the crossing.
    write_table(pd.DataFrame(mem_vs_slo), "t7_memory_vs_latency_ceiling",
                "Memory says hundreds of users fit; the latency SLO says single digits for long prompts")


def steady_state_capacity(cal: model.Calibration):
    """Model-predicted steady-state capacity under the SLOs (what the calculator will report)."""
    from capbench.simulator import Workload
    grid = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    cases = [("Unique 1,408-tok docs", Workload(1408, 100, 25, 20), True),
             ("Same doc, cache OFF", Workload(1547, 60, 0, 1535), False),
             ("Same doc, cache ON", Workload(1547, 60, 0, 1535), True),
             ("Short chat", Workload(42, 80, 20, 20), True)]
    out = []
    for label, w, caching in cases:
        rows = [simulate_closed_loop(cal.engine(), w, n, caching, n_requests=300, measure="steady").summary() for n in grid]
        d = pd.DataFrame(rows)
        rec = {"Workload": label, "Max req/s": f"{d.req_per_s.max():.2f}"}
        for s in slo.ALL_SLOS:
            rec[s.name] = slo.format_capacity(*slo.capacity(d, s))
        out.append(rec)
    write_table(pd.DataFrame(out), "t8_model_capacity_steady_state",
                "Model-predicted steady-state users per T4 (ramp-up and drain excluded)")


def main():
    df = legacy.load_legacy()
    cal = model.calibrate(df)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "calibration_legacy.json").write_text(json.dumps(cal.as_dict(), indent=2))
    v = model.validate(cal, df)
    v.to_csv(ROOT / "results" / "validation_legacy.csv", index=False)

    fig_throughput(df)
    fig_prefix_ablation(df, cal)
    fig_roofline(cal)
    fig_validation(v)
    fig_engine_timeline()
    fig_prefill_breakdown(cal, df)
    fig_attention_share(cal)
    laptop_assets()
    energy_and_crosscheck_tables()
    tables(df, cal, v)
    steady_state_capacity(cal)
    print(f"Wrote figures to {FIG} and tables to {TAB}")
    print(model.error_summary(v).to_string())


if __name__ == "__main__":
    main()
