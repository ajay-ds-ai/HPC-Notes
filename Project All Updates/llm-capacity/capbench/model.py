"""Calibrate the capacity model and validate it on held-out runs.

Calibration protocol (fixed before looking at validation error):
  * Prefill costs n*c1 (GEMMs) + c2*n*(s + n/2) (causal attention). Two single-user TTFTs that
    differ only in prompt length (42 vs 1,408 tokens) pin the total prefill time difference, so
    once c1 is known, c2 follows and the fixed costs cancel.
  * c1 and the decode terms (a, t_w, b1) are fitted on the TRAINING runs only: the prefix-caching-ON
    ablation (long context, decode-dominated) and the short-chat run (short context, many small
    prefills). Two contexts are needed to separate the weight-streaming floor t_w from the KV-read
    term b1. t_w and c1 are constrained to be no faster than the T4 datasheet roofline.
  * The client overhead is whatever single-user TTFT is left after prefill and one step.
Everything else (caching OFF, long-unique, shared-prefix, the second long run) is held out.

The module also provides the closed-form asymptotic bounds of operational analysis
(Denning & Buzen 1978): X(N) <= min(N / (R0 + Z), 1 / D) and R(N) >= max(R0, N*D - Z),
where D is the service demand at the bottleneck and R0 the no-contention response time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .legacy import load_legacy
from .simulator import EngineParams, Workload, simulate_closed_loop

TRAIN_RUNS = ("ablation_long_prefix_ON", "kaggle_t4_short")
HOLDOUT_RUNS = ("ablation_long_prefix_OFF", "kaggle_t4_longunique2", "kaggle_t4_longunique_low",
                "kaggle_t4_shared", "kaggle_t4_long")

# Tokens identical across requests within a run. The Qwen2.5 chat template prepends a default
# system prompt (about 20 tokens) when the request has none, so every workload shares at least that.
TEMPLATE_PREFIX = 20
SHARED_PREFIX = {"short": TEMPLATE_PREFIX, "shared-prefix": 505, "long": 1535, "long-unique": TEMPLATE_PREFIX}

# Output-length spread. "long" used one document with greedy decoding, so every answer was exactly
# 60 tokens (the CSVs confirm 60.0 at every level). The other workloads vary the prompt, so answers
# stop at different EOS positions; the legacy CSVs keep only means, so 25% of the mean is an assumed
# spread, to be replaced by the measured per-request distribution from the new harness.
OUTPUT_CV = {"short": 0.25, "shared-prefix": 0.25, "long": 0.0, "long-unique": 0.25}

# Physical floors from the T4 datasheet. Linear-layer compute: 2 x non-embedding params FLOPs per
# token at the dense FP16 tensor peak (Qwen2.5-1.5B: 2.62 GFLOP / 65 TFLOP/s = 40 us per token).
# Weight streaming: 3.09 GB of weights (incl. LM head) at 320 GB/s = 9.6 ms per iteration.
C1_FLOOR_S = 2 * 1.310e9 / 65e12
TW_FLOOR_S = 3.087e9 / 320e9


def workload_for(run_df: pd.DataFrame) -> Workload:
    wl = run_df["workload"].iloc[0]
    osl = int(round(run_df["out_tokens_per_req"].median()))
    return Workload(
        prompt_tokens=int(run_df["prompt_tokens"].iloc[0]),
        output_tokens=osl,
        output_tokens_sd=OUTPUT_CV[wl] * osl,
        shared_prefix_tokens=SHARED_PREFIX[wl],
    )


@dataclass
class Calibration:
    prefill_per_token_s: float
    prefill_per_token_ctx_s: float
    step_overhead_s: float
    weight_stream_s: float
    decode_per_ctx_token_s: float
    client_overhead_s: float
    train_rmsle: float

    def engine(self) -> EngineParams:
        return EngineParams(self.prefill_per_token_s, self.prefill_per_token_ctx_s, self.step_overhead_s,
                            self.weight_stream_s, self.decode_per_ctx_token_s, self.client_overhead_s)

    def prefill_time_s(self, tokens: int, cached: int = 0) -> float:
        """GPU time to prefill one prompt alone (chunking does not change the total)."""
        n = max(tokens - cached, 1)
        return max(n * self.prefill_per_token_s, self.weight_stream_s) + self.prefill_per_token_ctx_s * n * (cached + n / 2)

    def prefill_rate_tps(self, tokens: int) -> float:
        return tokens / self.prefill_time_s(tokens)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SingleUserAnchors:
    short_isl: float
    short_ttft: float
    long_isl: float
    long_ttft: float

    def c2_given(self, c1: float, tw: float) -> float:
        dt = self.long_ttft - self.short_ttft
        lin = max(c1 * self.long_isl, tw) - max(c1 * self.short_isl, tw)
        c2 = (dt - lin) / ((self.long_isl**2 - self.short_isl**2) / 2)
        return max(c2, 0.0)

    def overhead(self, a: float, c1: float, tw: float, c2: float) -> float:
        lin = max(c1 * self.short_isl, tw)
        return max(self.short_ttft - a - lin - c2 * self.short_isl**2 / 2, 0.0)


def single_user_anchors(df: pd.DataFrame) -> SingleUserAnchors:
    short = df[(df.run == "kaggle_t4_short") & (df.concurrency == 1)].iloc[0]
    long_ = df[(df.run == "kaggle_t4_longunique_low") & (df.concurrency == 1)].iloc[0]
    return SingleUserAnchors(float(short.prompt_tokens), float(short.ttft_p50),
                             float(long_.prompt_tokens), float(long_.ttft_p50))


def _params(theta, anchors: SingleUserAnchors) -> EngineParams:
    a, tw_excess, b1, c1_excess = np.exp(theta)
    c1, tw = C1_FLOOR_S + c1_excess, TW_FLOOR_S + tw_excess
    c2 = anchors.c2_given(c1, tw)
    return EngineParams(c1, c2, a, tw, b1, anchors.overhead(a, c1, tw, c2))


def simulate_run(params: EngineParams, run_df: pd.DataFrame, measure: str = "legacy",
                 n_requests: int = 400) -> pd.DataFrame:
    """Simulate every level of a legacy run. measure="legacy" reproduces how that run was measured
    (same request count, wall-clock throughput); measure="steady" gives the steady-state answer."""
    w = workload_for(run_df)
    caching = bool(run_df["prefix_caching"].iloc[0])
    rows = []
    for _, lvl in run_df.iterrows():
        n = int(lvl["requests"]) if measure == "legacy" else n_requests
        rows.append(simulate_closed_loop(params, w, int(lvl["concurrency"]), caching,
                                         n_requests=n, measure=measure).summary())
    return pd.DataFrame(rows)


def _loss(theta, anchors: SingleUserAnchors, train: dict[str, pd.DataFrame]) -> float:
    p = _params(theta, anchors)
    err = []
    for run_df in train.values():
        sim = simulate_run(p, run_df)
        err += list(np.log(sim["tpot_mean_ms"].values / run_df["tpot_mean_ms"].values))
        err += list(np.log(sim["req_per_s"].values / run_df["req_per_s"].values))
        err += list(np.log(sim["ttft_p50"].values / run_df["ttft_p50"].values))
    return float(np.sqrt(np.mean(np.square(err))))


def calibrate(df: pd.DataFrame | None = None) -> Calibration:
    df = load_legacy() if df is None else df
    anchors = single_user_anchors(df)
    # Exclude concurrency 1 from the decode fit: it follows the warm-up directly and shows
    # anomalously slow per-token times (see the clock-telemetry hypothesis in PROTOCOL.md).
    train = {r: df[(df.run == r) & (df.concurrency > 1)].reset_index(drop=True) for r in TRAIN_RUNS}
    x0 = np.log([0.004, 0.004, 5e-7, 4e-5])
    res = minimize(_loss, x0, args=(anchors, train), method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 600})
    p = _params(res.x, anchors)
    return Calibration(p.prefill_per_token_s, p.prefill_per_token_ctx_s, p.step_overhead_s,
                       p.weight_stream_s, p.decode_per_ctx_token_s, p.client_overhead_s, float(res.fun))


def validate(cal: Calibration, df: pd.DataFrame | None = None, runs=TRAIN_RUNS + HOLDOUT_RUNS) -> pd.DataFrame:
    df = load_legacy() if df is None else df
    out = []
    for r in runs:
        run_df = df[df.run == r].reset_index(drop=True)
        sim = simulate_run(cal.engine(), run_df)
        for i, row in run_df.iterrows():
            s = sim.iloc[i]
            out.append({
                "run": r, "split": "train" if r in TRAIN_RUNS else "holdout",
                "concurrency": int(row.concurrency),
                "rps_meas": row.req_per_s, "rps_pred": s.req_per_s,
                "lat_p50_meas": row.lat_p50, "lat_p50_pred": s.lat_p50,
                "ttft_p50_meas": row.ttft_p50, "ttft_p50_pred": s.ttft_p50,
                "tpot_meas": row.tpot_mean_ms, "tpot_pred": s.tpot_mean_ms,
                "prefill_time_share": s.prefill_time_share,
            })
    v = pd.DataFrame(out)
    for m in ("rps", "lat_p50", "ttft_p50", "tpot"):
        v[f"{m}_err_pct"] = 100 * (v[f"{m}_pred"] - v[f"{m}_meas"]) / v[f"{m}_meas"]
    return v


def error_summary(v: pd.DataFrame) -> pd.DataFrame:
    """Median absolute percentage error per run and metric."""
    cols = ["rps_err_pct", "lat_p50_err_pct", "ttft_p50_err_pct", "tpot_err_pct"]
    g = v.groupby(["split", "run"])[cols].apply(lambda x: x.abs().median()).round(1)
    return g.rename(columns=lambda c: "MdAPE " + c.replace("_err_pct", ""))


# ------------------------------------------------------------------------------------------
# Closed-form asymptotic bounds (operational analysis)
# ------------------------------------------------------------------------------------------
def prefill_service_demand(cal: Calibration, prompt_tokens: int, cached_tokens: int = 0) -> float:
    """GPU-seconds of prefill per request: the bottleneck demand D for long, uncached prompts."""
    return cal.prefill_time_s(prompt_tokens, cached_tokens)


def asymptotic_bounds(n: np.ndarray, demand_s: float, r0_s: float, think_s: float = 0.0):
    n = np.asarray(n, dtype=float)
    x = np.minimum(n / (r0_s + think_s), 1.0 / demand_s)
    r = np.maximum(r0_s, n * demand_s - think_s)
    return x, r


def knee(demand_s: float, r0_s: float, think_s: float = 0.0) -> float:
    """N* = (R0 + Z) / D: beyond this many users, extra users only add queueing delay."""
    return (r0_s + think_s) / demand_s


def scale_to_model(cal: Calibration, src, dst) -> Calibration:
    """H10: carry a calibration fitted on model ``src`` to model ``dst`` (both specs.ModelSpec) on the
    same GPU, scaling each fitted cost by the physical quantity it stands for:
      weight stream t_w   weight bytes read per decode step (layers + LM head)
      linear prefill c1   non-embedding parameters (2 FLOPs per parameter per token)
      attention c2        layers x query width (QK^T and PV FLOPs per token pair)
      decode KV read b1   KV bytes per token
    Fixed per-request client overhead is kept. The rule assumes each cost runs at the same fraction of
    peak on both models; both calibrations stream weights at ~1.8x the roofline floor (T4 1.5B: 1.81,
    laptop 0.5B: 1.87), which supports it for t_w. Small GEMMs are less efficient, so for a smaller model
    c1 is likely optimistic."""
    def q(m):
        return m.n_layers * m.n_heads * m.head_dim
    return Calibration(**{
        **cal.as_dict(),
        "weight_stream_s": cal.weight_stream_s * dst.weight_bytes_read_per_decode_step() / src.weight_bytes_read_per_decode_step(),
        "prefill_per_token_s": cal.prefill_per_token_s * dst.params_non_embedding / src.params_non_embedding,
        "prefill_per_token_ctx_s": cal.prefill_per_token_ctx_s * q(dst) / q(src),
        "decode_per_ctx_token_s": cal.decode_per_ctx_token_s * dst.kv_bytes_per_token() / src.kv_bytes_per_token(),
    })
