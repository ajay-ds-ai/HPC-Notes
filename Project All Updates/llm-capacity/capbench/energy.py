"""Energy and clock behaviour per load level, from the 0.5 s nvidia-smi log every run records.

For each level's measurement window:
  * active GPUs: those holding a model (memory.used above a threshold) during the window;
  * average power and energy (trapezoidal integral of power.draw, summed over active GPUs);
  * energy per request and per output token, and output tokens per joule (the Green500 view of
    serving: useful work per unit of energy);
  * mean SM clock and the share of samples throttled by the software power cap (bit 0x4 of
    clocks_throttle_reasons.active). A T4 is capped at 70 W, so under sustained load it trades
    clock speed for power, which shows up directly in achieved FLOP/s.

Idle GPUs on the same VM are excluded (they draw ~14 W on Kaggle T4s whether used or not); the
report states this basis.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz

THROTTLE_BITS = {
    0x1: "idle", 0x2: "app_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
}


def load_gpu_log(run_dir: Path) -> pd.DataFrame:
    p = Path(run_dir) / "gpu.csv"
    if not p.exists():
        return pd.DataFrame()
    g = pd.read_csv(p, skipinitialspace=True)
    g.columns = [c.strip() for c in g.columns]
    for c in ("power.draw", "clocks.sm", "clocks.mem", "utilization.gpu", "memory.used", "temperature.gpu"):
        if c in g:
            g[c] = pd.to_numeric(g[c], errors="coerce")
    reasons = g.get("clocks_throttle_reasons.active", pd.Series(["0x0"] * len(g)))
    g["throttle"] = reasons.astype(str).str.strip().apply(lambda s: int(s, 16) if s.startswith("0x") else 0)
    return g


def level_energy(run_dir: Path, active_mem_mib: float = 1000.0) -> pd.DataFrame:
    """One row per level: power, energy, tokens/J and clock/throttle statistics in its window."""
    run_dir = Path(run_dir)
    g = load_gpu_log(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    lv = pd.read_csv(run_dir / "levels.csv") if (run_dir / "levels.csv").exists() else None
    rows = []
    for i, m in enumerate(man["levels_meta"]):
        w0 = m["level_start"] + m["warmup_s"]
        w1 = w0 + m["measure_s"]
        win = g[(g.unix_time >= w0) & (g.unix_time < w1)] if not g.empty else g
        rec = {"level": m["level"], "level_value": m["level_value"]}
        if win.empty or win["power.draw"].isna().all():
            rows.append(rec)
            continue
        active = sorted(win.loc[win["memory.used"] > active_mem_mib, "index"].unique())
        energy = 0.0
        for idx in active:
            s = win[win["index"] == idx].sort_values("unix_time")
            energy += float(_trapz(s["power.draw"], s["unix_time"])) if len(s) > 1 else 0.0
        span = float(win.unix_time.max() - win.unix_time.min()) or float(m["measure_s"])
        act = win[win["index"].isin(active)]
        rec.update({
            "active_gpus": len(active),
            "power_w": energy / span if span else float("nan"),  # summed over active GPUs
            "energy_j": energy * m["measure_s"] / span if span else float("nan"),  # scaled to the window
            "sm_clock_mhz": float(act["clocks.sm"].mean()),
            "power_capped_share": float(((act["throttle"] & 0x4) > 0).mean()),
            "temperature_c": float(act["temperature.gpu"].mean()),
            "utilization_pct": float(act["utilization.gpu"].mean()),
        })
        if lv is not None and i < len(lv):
            row = lv.iloc[i]
            done = row["req_per_s"] * m["measure_s"]
            toks = row["out_tokens_per_s"] * m["measure_s"]
            rec["j_per_request"] = rec["energy_j"] / done if done else float("nan")
            rec["j_per_output_token"] = rec["energy_j"] / toks if toks else float("nan")
            rec["output_tokens_per_j"] = toks / rec["energy_j"] if rec["energy_j"] else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def throttle_summary(run_dir: Path) -> dict:
    """Share of busy samples (utilization > 50%) carrying each throttle reason."""
    g = load_gpu_log(run_dir)
    busy = g[g["utilization.gpu"] > 50]
    if busy.empty:
        return {}
    return {name: float(((busy["throttle"] & bit) > 0).mean()) for bit, name in THROTTLE_BITS.items()
            if ((busy["throttle"] & bit) > 0).any()}
