"""Strong and weak scaling of LLM serving across GPUs (course deliverable: scaling plot + efficiency).

Throughput-oriented definitions, for n GPUs against one:
  strong scaling   same offered load N:   S(N) = X_n(N) / X_1(N),     efficiency E = S / n
  weak scaling     load grows with GPUs:  E_w(N) = X_n(nN) / (n X_1(N)); scaled speed-up X_n(nN) / X_1(N)
  latency scaling  one request alone:     S_lat = R_1 / R_n (only tensor parallelism can speed this up)

Amdahl's law for the single-request speed-up gives the serial fraction f:
  S = 1 / (f + (1 - f) / n)   =>   f = (n / S - 1) / (n - 1)
For TP, f absorbs what does not split across GPUs: all-reduce latency, sampling, scheduling.
Gustafson's view: weak scaling asks whether n GPUs serve n times the users at the same latency.
"""
from __future__ import annotations

import pandas as pd


def amdahl_serial_fraction(speedup: float, n: int = 2) -> float:
    if speedup <= 0:
        return float("nan")
    return (n / speedup - 1) / (n - 1)


def amdahl_speedup(serial_fraction: float, n: int) -> float:
    return 1 / (serial_fraction + (1 - serial_fraction) / n)


def strong_scaling(summ: pd.DataFrame, single: str, multi: str, n: int = 2, metric: str = "req_per_s") -> pd.DataFrame:
    """Per level present in both configs: speed-up and parallel efficiency at equal offered load."""
    a = summ[summ.config == single].set_index("level_value")[metric]
    b = summ[summ.config == multi].set_index("level_value")[metric]
    lv = sorted(set(a.index) & set(b.index))
    out = pd.DataFrame({"level": lv, "x_1gpu": [a[x] for x in lv], f"x_{n}gpu": [b[x] for x in lv]})
    out["speedup"] = out[f"x_{n}gpu"] / out["x_1gpu"]
    out["efficiency"] = out["speedup"] / n
    out["config"] = multi
    return out


def weak_scaling(summ: pd.DataFrame, single: str, multi: str, n: int = 2) -> pd.DataFrame:
    """Pairs (single at N, multi at nN): throughput efficiency and p95 latency ratio (1.0 = perfect)."""
    a = summ[summ.config == single].set_index("level_value")
    b = summ[summ.config == multi].set_index("level_value")
    rows = []
    for level in sorted(a.index):
        if n * level in b.index:
            x1, xn = a.loc[level, "req_per_s"], b.loc[n * level, "req_per_s"]
            rows.append({"config": multi, "users_per_gpu": level, "users_total": n * level,
                         "x_1gpu": x1, f"x_{n}gpu": xn, "scaled_speedup": xn / x1, "weak_efficiency": xn / (n * x1),
                         "p95_ratio": b.loc[n * level, "lat_p95"] / a.loc[level, "lat_p95"]})
    return pd.DataFrame(rows)


def latency_speedup(summ: pd.DataFrame, single: str, multi: str, level: float = 1, n: int = 2) -> dict:
    """Single-request (level 1) speed-up of TTFT (prefill) and TPOT (decode), with Amdahl serial fractions."""
    a = summ[(summ.config == single) & (summ.level_value == level)]
    b = summ[(summ.config == multi) & (summ.level_value == level)]
    if a.empty or b.empty:
        return {}
    out = {"config": multi}
    for m, name in (("ttft_p50", "prefill"), ("tpot_mean_ms", "decode"), ("lat_p50", "end_to_end")):
        if m in a and m in b:
            s = float(a[m].iloc[0] / b[m].iloc[0])
            out[f"{name}_speedup"] = s
            out[f"{name}_serial_fraction"] = amdahl_serial_fraction(s, n)
    return out
