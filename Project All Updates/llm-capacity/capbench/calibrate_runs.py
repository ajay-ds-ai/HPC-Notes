"""Calibrate the engine cost model from new-harness microbenchmark runs, then predict held-out runs.

This is the protocol of PROTOCOL.md §6, applied to any hardware:
  * Prefill runs (E1_calib_prefill): single-user TTFT for a sweep of prompt lengths L, cache off.
        TTFT(L) = o + max(c1 L, t_w) + c2 L^2 / 2
  * Decode runs (E1_calib_decode): closed-loop TPOT at batch B with mean context ctx.
        TPOT(B) = max(B c1, t_w) + b1 B ctx
  The fixed per-iteration overhead a is folded into t_w (the two cannot be separated from these
  measurements; the legacy fit found the same). o (client/HTTP) is what single-user TTFT leaves over.
  * Prediction: the simulator, in steady-state mode, for every level of every held-out run, using
    only the workload recorded in each run's manifest.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .model import Calibration
from .simulator import EngineParams, Workload, simulate_closed_loop

CHAT_TEMPLATE_TOKENS = 20   # Qwen2.5 default system prompt, shared by every request
DOC_TAIL_TOKENS = 40        # unique salt + question after the shared document


def load_runs(results_dir: Path, experiment: str) -> pd.DataFrame:
    """One row per (config, repeat, level) with the workload and server facts attached."""
    rows = []
    for lv in sorted(Path(results_dir).glob(f"runs/{experiment}/*/rep*/levels.csv")):
        rep = lv.parent
        man = json.loads((rep / "manifest.json").read_text())
        d = pd.read_csv(lv)
        d["config"], d["repeat"] = rep.parts[-2], int(rep.name[3:])
        wl = man["workload"]
        d["output_tokens_cfg"] = wl["output_tokens"]
        d["output_tokens_min"] = wl.get("output_tokens_min", 0)
        d["reuse"] = wl.get("reuse", 0.0)
        d["kind"] = wl["kind"]
        d["caching"] = "--no-enable-prefix-caching" not in man.get("server_cmd", "")
        log = rep / "server.log"
        m = re.search(r"max_num_batched_tokens[=:]\s*(\d+)", log.read_text(errors="replace")) if log.exists() else None
        d["max_num_batched_tokens"] = int(m.group(1)) if m else 2048
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fit(prefill: pd.DataFrame, decode: pd.DataFrame, tw_floor: float, c1_floor: float) -> Calibration:
    L = prefill["prompt_tokens_mean"].to_numpy(float)
    ttft = prefill["ttft_p50"].to_numpy(float)
    B = decode["level_value"].to_numpy(float)
    ctx = (decode["prompt_tokens_mean"] + decode["output_tokens_mean"] / 2).to_numpy(float)
    tpot = decode["tpot_mean_ms"].to_numpy(float) / 1e3

    def unpack(p):
        o, tw_x, c1_x, c2, b1 = p
        return o, tw_floor + tw_x, c1_floor + c1_x, c2, b1

    def resid(p):
        o, tw, c1, c2, b1 = unpack(p)
        r_pf = (o + np.maximum(c1 * L, tw) + c2 * L**2 / 2 - ttft) / ttft
        r_dc = (np.maximum(B * c1, tw) + b1 * B * ctx - tpot) / tpot
        return np.r_[r_pf, r_dc]

    p0 = [0.01, tw_floor, c1_floor, 1e-8, 1e-7]
    r = least_squares(resid, p0, bounds=([0, 0, 0, 0, 0], [1, 1, 1, 1e-4, 1e-4]))
    o, tw, c1, c2, b1 = unpack(r.x)
    return Calibration(c1, c2, 0.0, tw, b1, o, float(np.sqrt(np.mean(r.fun**2))))


def workload_of(row: pd.Series) -> Workload:
    prompt = int(round(row["prompt_tokens_mean"]))
    if row["output_tokens_min"]:
        lo, hi = row["output_tokens_min"], row["output_tokens_cfg"]
        osl, sd = (lo + hi) / 2, (hi - lo) / np.sqrt(12)
    else:
        osl, sd = row["output_tokens_cfg"], 0.0
    if row["kind"] == "doc" and row["reuse"] > 0:
        shared, reuse = prompt - DOC_TAIL_TOKENS, row["reuse"]
    else:
        shared, reuse = CHAT_TEMPLATE_TOKENS, 1.0
    return Workload(prompt, int(round(osl)), sd, shared, reuse)


def predict(cal: Calibration, runs: pd.DataFrame, n_requests: int = 300) -> pd.DataFrame:
    out = []
    for _, row in runs.iterrows():
        p = cal.engine()
        p = EngineParams(**{**p.__dict__, "max_num_batched_tokens": int(row["max_num_batched_tokens"])})
        sim = simulate_closed_loop(p, workload_of(row), int(row["level_value"]), bool(row["caching"]),
                                   n_requests=max(n_requests, 6 * int(row["level_value"])), measure="steady").summary()
        out.append({"config": row["config"], "repeat": row["repeat"], "level": int(row["level_value"]),
                    "rps_meas": row["req_per_s"], "rps_pred": sim["req_per_s"],
                    "lat_p50_meas": row["lat_p50"], "lat_p50_pred": sim["lat_p50"],
                    "ttft_p50_meas": row["ttft_p50"], "ttft_p50_pred": sim["ttft_p50"],
                    "tpot_meas": row["tpot_mean_ms"], "tpot_pred": sim["tpot_mean_ms"]})
    v = pd.DataFrame(out)
    for m in ("rps", "lat_p50", "ttft_p50", "tpot"):
        v[f"{m}_err_pct"] = 100 * (v[f"{m}_pred"] - v[f"{m}_meas"]) / v[f"{m}_meas"]
    return v
