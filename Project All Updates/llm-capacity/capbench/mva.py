"""Closed-form capacity: exact Mean Value Analysis with a load-dependent GPU (D5).

Model. A closed system of N users. Each cycles between a delay centre (think time Z plus client
overhead) and one load-dependent service centre, the GPU. With j requests resident, a continuous-
batching engine completes them at rate mu(j): every resident request gets its prompt processed once
and then shares each decode iteration with the others,

    mu(j) = j / ( j * D_pf  +  OSL * t_step(j) ),
    t_step(j) = a + max(j * c1, t_w) + b1 * j * ctx

using the calibrated per-iteration cost model (capbench/model.py): D_pf is the GPU time of one
prefill (only the uncached part of the prompt), OSL the answer length, ctx the mean context.

Exact MVA for one load-dependent centre (Reiser and Lavenberg 1980; Lazowska et al. 1984, ch. 8):
    R(n)   = sum_{j=1..n} j / mu(j) * p(j-1 | n-1)
    X(n)   = n / (Z + R(n))
    p(j|n) = X(n) / mu(j) * p(j-1 | n-1),   p(0|n) = 1 - sum_j p(j|n)
It returns mean throughput and mean response time only (no percentiles): that is the price of a
formula. The simulator gives distributions; the two should agree on the means.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Calibration
from .simulator import Workload


def prefill_demand(cal: Calibration, w: Workload, prefix_caching: bool, block: int = 16) -> float:
    """Expected GPU seconds of prefill per request, averaging shared (cached) and unique prompts."""
    full = cal.prefill_time_s(w.prompt_tokens)
    if not prefix_caching or not w.shared_prefix_tokens:
        return full
    hit = (w.shared_prefix_tokens // block) * block
    cached = cal.prefill_time_s(w.prompt_tokens, hit)
    return w.reuse_fraction * cached + (1 - w.reuse_fraction) * full


def step_time(cal: Calibration, j: int, ctx: float) -> float:
    return cal.step_overhead_s + max(j * cal.prefill_per_token_s, cal.weight_stream_s) + cal.decode_per_ctx_token_s * j * ctx


def service_rate(cal: Calibration, w: Workload, j: int, prefix_caching: bool, max_batch: int = 256) -> float:
    """Completions per second with j requests resident (batch capped at the engine's max_num_seqs)."""
    b = min(j, max_batch)
    ctx = w.prompt_tokens + w.output_tokens / 2
    cycle = b * prefill_demand(cal, w, prefix_caching) + w.output_tokens * step_time(cal, b, ctx)
    return b / cycle


def mva(cal: Calibration, w: Workload, n_max: int, prefix_caching: bool, think_s: float | None = None) -> pd.DataFrame:
    """Exact load-dependent MVA for N = 1..n_max. Response time includes the client overhead."""
    z = (w.think_time_s if think_s is None else think_s) + cal.client_overhead_s
    mu = np.array([np.nan] + [service_rate(cal, w, j, prefix_caching) for j in range(1, n_max + 1)])
    p = np.zeros(n_max + 1)
    p[0] = 1.0
    rows = []
    for n in range(1, n_max + 1):
        j = np.arange(1, n + 1)
        r = float(np.sum(j / mu[1:n + 1] * p[:n]))
        x = n / (z + r)
        new = np.zeros(n_max + 1)
        new[1:n + 1] = x / mu[1:n + 1] * p[:n]
        new[0] = max(0.0, 1.0 - new[1:].sum())
        p = new
        rows.append({"n": n, "X": x, "R": r + cal.client_overhead_s, "gpu_queue": x * r,
                     "utilisation": 1 - p[0], "mu_n": mu[n]})
    return pd.DataFrame(rows)


def capacity_mean_latency(table: pd.DataFrame, r_max_s: float) -> float:
    """Largest N with mean response time <= r_max_s (interpolated)."""
    ok = table[table.R <= r_max_s]
    if ok.empty:
        return 0.0
    last = int(ok.n.max())
    if last == int(table.n.max()):
        return float(last)
    r0, r1 = table.loc[table.n == last, "R"].iloc[0], table.loc[table.n == last + 1, "R"].iloc[0]
    return last + (r_max_s - r0) / (r1 - r0)
