"""Statistics for per-request benchmark records.

Definitions used throughout the report:
  * Measurement window: [level_start + warmup_s, level_start + warmup_s + measure_s].
  * Throughput: completions whose end time falls in the window, divided by the window length.
    (Counting completions, not sends, keeps Little's law consistent: N = X * R.)
  * Latency percentiles: over requests *sent* in the window, so a slow tail is never excluded by
    finishing after the window closes (the harness drains in-flight requests before moving on).
  * TPOT: (latency - TTFT) / (output_tokens - 1), per request. ITL: gaps between streamed chunks.
  * Goodput: completions in the window that met every SLO clause, per second.
  * Uncertainty: within a run, 95% bootstrap CIs over requests; across repeats (independent
    server restarts), a Student-t 95% CI over the per-repeat values.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from .slo import SLO


def load_requests(run_dir: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in (Path(run_dir) / "requests.jsonl").read_text().splitlines() if line]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["tpot"] = (df["latency"] - df["ttft"]) / np.maximum(df["output_tokens"] - 1, 1)
    return df


def bootstrap_ci(x: np.ndarray, stat=np.median, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        v = float(stat(x)) if len(x) else float("nan")
        return v, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.apply_along_axis(stat, 1, x[idx])
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def p95(x):
    return np.percentile(x, 95)


def meets_slo(df: pd.DataFrame, slo: SLO) -> pd.Series:
    ok = df["ok"].astype(bool)
    if np.isfinite(slo.ttft_p95_s):
        ok &= df["ttft"] <= slo.ttft_p95_s
    if np.isfinite(slo.tpot_ms):
        ok &= 1e3 * df["tpot"] <= slo.tpot_ms
    if slo.e2e_p95_s is not None:
        ok &= df["latency"] <= slo.e2e_p95_s
    return ok


def summarize_level(req: pd.DataFrame, level_meta: dict, slos: tuple[SLO, ...] = ()) -> dict:
    """One row per (run, level): steady-state throughput, latency percentiles with CIs, goodput."""
    w0 = level_meta["level_start"] + level_meta["warmup_s"]
    w1 = w0 + level_meta["measure_s"]
    sent = req[(req.t_send >= w0) & (req.t_send < w1)]
    ok = sent[sent.ok]
    ended = req[req.ok & (req.t_end >= w0) & (req.t_end < w1)]
    out = {
        "level": level_meta["level"], "mode": level_meta["mode"],
        "sent_in_window": len(sent), "errors": int((~sent.ok).sum()),
        "req_per_s": len(ended) / level_meta["measure_s"],
        "out_tokens_per_s": ended["output_tokens"].sum() / level_meta["measure_s"],
        "prompt_tokens_mean": ok["prompt_tokens"].mean() if len(ok) else float("nan"),
        "output_tokens_mean": ok["output_tokens"].mean() if len(ok) else float("nan"),
        "in_flight_mean": float(level_meta.get("in_flight_mean", float("nan"))),
    }
    for col, fn, name in [("ttft", np.median, "ttft_p50"), ("ttft", p95, "ttft_p95"),
                          ("latency", np.median, "lat_p50"), ("latency", p95, "lat_p95"),
                          ("tpot", np.mean, "tpot_mean")]:
        v, lo, hi = bootstrap_ci(ok[col].to_numpy(), fn)
        scale = 1e3 if col == "tpot" else 1.0
        suffix = "_ms" if col == "tpot" else ""
        out[name + suffix], out[name + suffix + "_lo"], out[name + suffix + "_hi"] = v * scale, lo * scale, hi * scale
    out["lat_p99"] = float(np.percentile(ok["latency"], 99)) if len(ok) else float("nan")
    out["lat_mean"] = float(ok["latency"].mean()) if len(ok) else float("nan")  # what MVA predicts
    itl = np.concatenate([np.asarray(x, dtype=float) for x in ok.get("itl", []) if x]) if len(ok) and "itl" in ok else np.array([])
    out["itl_p50_ms"] = 1e3 * float(np.median(itl)) if itl.size else float("nan")
    out["itl_p99_ms"] = 1e3 * float(np.percentile(itl, 99)) if itl.size else float("nan")
    for s in slos:
        good = ended[meets_slo(ended, s)]
        out[f"goodput_{s.name}"] = len(good) / level_meta["measure_s"]
        out[f"slo_attain_{s.name}"] = float(meets_slo(sent, s).mean()) if len(sent) else float("nan")
    # Little's law check: mean in-flight requests should equal throughput x mean latency.
    if len(ok):
        out["littles_law_N"] = out["req_per_s"] * ok["latency"].mean()
    return out


def across_repeats(levels: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean and Student-t 95% CI of each metric over repeats that share ``keys``."""
    rows = []
    for k, g in levels.groupby(keys):
        rec = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        rec["n_repeats"] = len(g)
        for m in metrics:
            x = g[m].dropna().to_numpy(dtype=float)
            mean = float(np.mean(x)) if len(x) else float("nan")
            half = float(sps.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
            rec[m], rec[m + "_ci95"] = mean, half
            rec[m + "_cv"] = float(np.std(x, ddof=1) / mean) if len(x) > 1 and mean else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def welch_speedup(a: np.ndarray, b: np.ndarray) -> dict:
    """Is configuration b faster than a? Ratio of means and a Welch t-test across repeats."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = sps.ttest_ind(b, a, equal_var=False) if len(a) > 1 and len(b) > 1 else None
    return {"ratio": float(b.mean() / a.mean()), "p_value": float(t.pvalue) if t else float("nan")}


# ------------------------------------------------------------------------------------------
# Uncertainty of derived quantities (enhancement A4)
# ------------------------------------------------------------------------------------------
def _level_metrics(req: pd.DataFrame) -> dict:
    ok = req[req.ok]
    if ok.empty:
        return {"ttft_p95": np.inf, "tpot_mean_ms": np.inf, "lat_p95": np.inf}
    return {"ttft_p95": float(np.percentile(ok.ttft, 95)),
            "tpot_mean_ms": 1e3 * float(ok.tpot.mean()),
            "lat_p95": float(np.percentile(ok.latency, 95))}


def capacity_bootstrap(run_dirs: list[Path], slo: SLO, n_boot: int = 500, seed: int = 0) -> dict:
    """95% CI of capacity-under-SLO for one configuration, by a two-level (hierarchical) bootstrap:
    resample repeats, then requests within each (repeat, level). Captures both run-to-run and
    request-to-request variation, so the CI is honest about where the SLO crossing could fall.
    Only requests sent inside each level's measurement window are used (same rule as summarize_level)."""
    from .slo import capacity

    reps = []
    for d in run_dirs:
        req = load_requests(d)
        man = json.loads((Path(d) / "manifest.json").read_text())
        per_level = {}
        for m in man["levels_meta"]:
            w0 = m["level_start"] + m["warmup_s"]
            w1 = w0 + m["measure_s"]
            sel = req[(req.level == m["level"]) & (req.t_send >= w0) & (req.t_send < w1)]
            per_level[m["level_value"]] = sel.reset_index(drop=True)
        reps.append(per_level)
    levels = sorted(set.intersection(*(set(r) for r in reps)))
    rng = np.random.default_rng(seed)

    def cap_of(samples: dict) -> float:
        rows = [{"concurrency": lv, **_level_metrics(samples[lv])} for lv in levels]
        users, how = capacity(pd.DataFrame(rows), slo)
        return users

    point = cap_of({lv: pd.concat([r[lv] for r in reps]) for lv in levels})
    boots = []
    for _ in range(n_boot):
        chosen = [reps[i] for i in rng.integers(0, len(reps), len(reps))]
        sample = {}
        for lv in levels:
            pooled = pd.concat([r[lv].iloc[rng.integers(0, len(r[lv]), len(r[lv]))] for r in chosen if len(r[lv])])
            sample[lv] = pooled
        boots.append(cap_of(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"capacity": point, "ci_lo": float(lo), "ci_hi": float(hi), "n_repeats": len(reps),
            "levels": levels, "censored_high": bool(np.mean(np.isclose(boots, levels[-1])) > 0.5)}


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference (b - a) with small-sample correction; |g| > 0.8 is 'large'."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("inf") if b.mean() != a.mean() else 0.0
    return float((b.mean() - a.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def ratio_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Speed-up mean(b)/mean(a) with a bootstrap 95% CI over repeats."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    r = [b[rng.integers(0, len(b), len(b))].mean() / a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(b.mean() / a.mean()), float(lo), float(hi)


def repeats_needed(cv: float, half_width: float, max_n: int = 30) -> int:
    """Smallest n with a Student-t 95% CI half-width <= half_width (relative), given the run-to-run CV."""
    for n in range(2, max_n + 1):
        if sps.t.ppf(0.975, n - 1) * cv / np.sqrt(n) <= half_width:
            return n
    return max_n
