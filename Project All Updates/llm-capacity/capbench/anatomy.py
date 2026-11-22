"""Tail-latency anatomy (F2): what is the p95 request made of?

Every request's end-to-end latency splits exactly into three parts, from its own token timestamps:
  first token  TTFT: queueing for admission + prefill (+ the first sampling step)
  steady       (output tokens - 1) x the request's own median inter-token gap: decode at its batch's pace
  stalls       the excess of every gap above STALL_FACTOR x that median: iterations in which the engine
               spent its time on someone else's prompt (a prefill chunk) or a scheduling hiccup
so latency = TTFT + steady + stalls (+ a rounding remainder from gaps below the median, folded into steady).

Comparing typical (p50-latency) requests with slow (p95) ones shows whether the tail comes from
waiting to start, from a slower decode pace, or from stalls; chunked-prefill budgets trade the last two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STALL_FACTOR = 3.0


def decompose(req: pd.DataFrame, stall_factor: float = STALL_FACTOR) -> pd.DataFrame:
    rows = []
    for _, r in req[req.ok].iterrows():
        itl = np.asarray(r.itl if isinstance(r.itl, (list, np.ndarray)) else [], dtype=float)
        decode = float(r.latency - r.ttft)
        if itl.size == 0:
            rows.append({"ttft": r.ttft, "steady": decode, "stalls": 0.0, "n_stalls": 0, "latency": r.latency})
            continue
        med = float(np.median(itl))
        excess = np.clip(itl - stall_factor * med, 0, None)
        stalls = float(excess.sum())
        rows.append({"ttft": float(r.ttft), "steady": decode - stalls, "stalls": stalls,
                     "n_stalls": int((itl > stall_factor * med).sum()), "latency": float(r.latency),
                     "itl_median": med, "itl_max": float(itl.max())})
    return pd.DataFrame(rows)


def tail_profile(parts: pd.DataFrame, q_typical: float = 0.5, q_tail: float = 0.95, band: float = 0.05) -> pd.DataFrame:
    """Mean composition of requests near the median latency vs near the tail quantile."""
    out = []
    for name, q in (("typical (p50)", q_typical), ("tail (p95)", q_tail)):
        lo, hi = parts.latency.quantile(max(0.0, q - band)), parts.latency.quantile(min(1.0, q + band))
        sel = parts[(parts.latency >= lo) & (parts.latency <= hi)]
        out.append({"group": name, "n": len(sel), "latency": sel.latency.mean(), "ttft": sel.ttft.mean(),
                    "steady": sel.steady.mean(), "stalls": sel.stalls.mean(), "stalls_per_req": sel.n_stalls.mean()})
    return pd.DataFrame(out)
