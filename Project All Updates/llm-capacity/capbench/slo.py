"""Service-level objectives and capacity-under-SLO.

Capacity is defined as the largest number of concurrent closed-loop users for which every SLO
clause holds. Between two measured concurrency levels the metric is interpolated linearly in N,
so capacity is reported as a real number and rounded down when quoted as "users".

SLO choice. A single-user T4 already needs ~20 ms per output token, so an ITL target at or below
20 ms would make capacity zero by construction; the thresholds below sit above that floor.
Human reading speed (~5-8 words/s, i.e. ~130-200 ms/token) bounds how slow streaming may get.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SLO:
    name: str
    ttft_p95_s: float
    tpot_ms: float  # mean time per output token (the legacy CSVs record only the mean)
    e2e_p95_s: float | None = None

    def describe(self) -> str:
        parts = []
        if np.isfinite(self.ttft_p95_s):
            parts.append(f"TTFT p95 <= {self.ttft_p95_s:g} s")
        if np.isfinite(self.tpot_ms):
            parts.append(f"TPOT <= {self.tpot_ms:g} ms")
        if self.e2e_p95_s is not None:
            parts.append(f"end-to-end p95 <= {self.e2e_p95_s:g} s")
        return ", ".join(parts)


STRICT = SLO("strict", ttft_p95_s=1.0, tpot_ms=50.0)
RELAXED = SLO("relaxed", ttft_p95_s=2.0, tpot_ms=100.0)
E2E_5S = SLO("p95<=5s", ttft_p95_s=float("inf"), tpot_ms=float("inf"), e2e_p95_s=5.0)
E2E_10S = SLO("p95<=10s", ttft_p95_s=float("inf"), tpot_ms=float("inf"), e2e_p95_s=10.0)
ALL_SLOS = (STRICT, RELAXED, E2E_5S, E2E_10S)


def _crossing(n: np.ndarray, y: np.ndarray, limit: float) -> tuple[float, str]:
    """Largest N with y(N) <= limit, interpolating linearly between levels."""
    ok = y <= limit
    if not ok[0]:
        return float(n[0]), "below lowest level"  # capacity < n[0]
    if ok.all():
        return float(n[-1]), "not reached"
    i = int(np.argmin(ok)) - 1  # last level before the first violation
    n0, n1, y0, y1 = n[i], n[i + 1], y[i], y[i + 1]
    return float(n0 + (limit - y0) * (n1 - n0) / (y1 - y0)), "interpolated"


def capacity(run_df: pd.DataFrame, slo: SLO) -> tuple[float, str]:
    """Capacity of one run under one SLO. Returns (users, how) where how explains the bound."""
    d = run_df.sort_values("concurrency")
    n = d["concurrency"].to_numpy(dtype=float)
    clauses = [(d["ttft_p95"].to_numpy(), slo.ttft_p95_s), (d["tpot_mean_ms"].to_numpy(), slo.tpot_ms)]
    if slo.e2e_p95_s is not None:
        clauses.append((d["lat_p95"].to_numpy(), slo.e2e_p95_s))
    results = [_crossing(n, y, lim) for y, lim in clauses if np.isfinite(lim)]
    below = [r for r in results if r[1] == "below lowest level"]
    if below:
        return below[0]
    return min(results, key=lambda r: r[0])


def format_capacity(users: float, how: str) -> str:
    if how == "not reached":
        return f">= {users:.0f}"
    if how == "below lowest level":
        return f"< {users:.0f}"
    return f"{users:.1f}"
