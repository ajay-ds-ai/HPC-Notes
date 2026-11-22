#!/usr/bin/env python3
"""Fleet planner: how many GPUs does an organisation need for its chatbot, and what does it cost?

Turns the calibrated engine model into the answer the project set out to give:

  1. Users per GPU: the largest closed-loop population one GPU serves inside the SLO, found by
     bisection on the iteration-level simulator. Users alternate between asking (the workload mix)
     and thinking (exponential think time), like people in a chat session.
  2. GPUs = ceil(active users at peak / (users per GPU x replica efficiency)), checked against the
     KV-memory ceiling. Replicas sit behind a load balancer (servers/router.py); replica efficiency
     is the measured data-parallel scaling factor (E11), 1.0 until measured.
  3. Cost: GPU-hours at an assumed hourly price; cost per million output tokens at the operating point.

    python scripts/plan_fleet.py                                   # default scenario table + figure
    python scripts/plan_fleet.py --employees 1000 --peak-active 0.1 --think-s 30 --doc-share 0.2

Every number depends on stated assumptions (peak activity, think time, mix, price); the output
lists them next to the result, and a sensitivity table shows which ones matter.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import slo, specs  # noqa: E402
from capbench.model import Calibration  # noqa: E402
from capbench.simulator import Workload, simulate_closed_loop  # noqa: E402
from make_report_assets import AQUA, BLUE, INK, INK2, ORANGE, save, write_table  # noqa: E402

SLOS = {s.name: s for s in slo.ALL_SLOS}


def workload_mix(doc_share: float, doc_reuse: float, think_s: float) -> list[tuple[float, Workload]]:
    """Chat: ~60-token question, 16-256-token answer. Document Q&A: 1,500-token document + question,
    128-token answer; a fraction doc_reuse of documents are shared (e.g. a policy manual)."""
    chat = Workload(60, 136, (256 - 16) / math.sqrt(12), 20, 1.0, think_s)
    doc = Workload(1500, 128, 0.0, 1460, doc_reuse, think_s)
    mix = []
    if doc_share < 1:
        mix.append((1 - doc_share, chat))
    if doc_share > 0:
        mix.append((doc_share, doc))
    return mix


def meets(cal: Calibration, mix, n: int, target: slo.SLO, seed: int = 0) -> tuple[bool, dict]:
    r = simulate_closed_loop(cal.engine(), mix, n, prefix_caching=True, n_requests=max(400, 4 * n),
                             warmup_requests=max(n, 50), seed=seed, measure="steady")
    s = r.summary()
    ok = s["ttft_p95"] <= target.ttft_p95_s and s["tpot_mean_ms"] <= target.tpot_ms
    if target.e2e_p95_s is not None:
        ok = ok and s["lat_p95"] <= target.e2e_p95_s
    s["out_tokens_per_s"] = r.out_tokens_per_s
    return ok, s


_CACHE: dict = {}


def users_per_gpu(cal: Calibration, mix, target: slo.SLO, n_max: int = 2048) -> tuple[int, dict]:
    """Largest N meeting the SLO (bisection; assumes SLO violation is monotone in N). Cached: it
    depends only on the workload and SLO, not on headcount."""
    key = (id(cal), repr(mix), target.name)
    if key not in _CACHE:
        _CACHE[key] = _users_per_gpu(cal, mix, target, n_max)
    return _CACHE[key]


def _users_per_gpu(cal: Calibration, mix, target: slo.SLO, n_max: int) -> tuple[int, dict]:
    ok1, s1 = meets(cal, mix, 1, target)
    if not ok1:
        return 0, s1
    lo, hi, best = 1, 2, s1
    while hi <= n_max:
        ok, s = meets(cal, mix, hi, target)
        if not ok:
            break
        lo, best, hi = hi, s, hi * 2
    hi = min(hi, n_max)
    while hi - lo > max(1, lo // 50):  # ~2% resolution
        mid = (lo + hi) // 2
        ok, s = meets(cal, mix, mid, target)
        if ok:
            lo, best = mid, s
        else:
            hi = mid
    return lo, best


def plan(cal, model_spec, kv_tokens, employees, peak_active, think_s, doc_share, doc_reuse, target,
         price, replica_eff) -> dict:
    mix = workload_mix(doc_share, doc_reuse, think_s)
    n_gpu, s = users_per_gpu(cal, mix, target)
    mean_seq = sum(w * (wl.prompt_tokens + wl.output_tokens) for w, wl in mix)
    mem_users = int(kv_tokens // mean_seq)  # if every user had a sequence resident at once (upper bound on need)
    per_gpu = min(n_gpu, mem_users) * replica_eff
    active = math.ceil(employees * peak_active)
    gpus = max(1, math.ceil(active / per_gpu)) if per_gpu > 0 else float("inf")
    tok_s = s.get("out_tokens_per_s", float("nan"))
    return {"employees": employees, "active_at_peak": active, "users_per_gpu": n_gpu,
            "binding": "memory" if mem_users < n_gpu else "latency", "gpus": gpus,
            "usd_per_hour": gpus * price, "usd_per_M_output_tokens": price / (tok_s * 3600) * 1e6 if tok_s else float("nan"),
            "p95_latency_s": s.get("lat_p95"), "ttft_p95_s": s.get("ttft_p95"), "tpot_ms": s.get("tpot_mean_ms")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--employees", type=int, nargs="+", default=[100, 250, 500, 1000, 2500, 5000])
    ap.add_argument("--peak-active", type=float, default=0.10, help="share of employees in a chat session at the peak hour (assumption)")
    ap.add_argument("--think-s", type=float, default=30.0, help="mean seconds between a user's requests (assumption)")
    ap.add_argument("--doc-share", type=float, default=0.2, help="share of requests that are 1,500-token document Q&A")
    ap.add_argument("--doc-reuse", type=float, default=0.5, help="share of document requests on a shared document")
    ap.add_argument("--slo", choices=sorted(SLOS), default="strict")
    ap.add_argument("--price-per-gpu-hour", type=float, default=0.35, help="USD, on-demand T4 (assumption; check current rates)")
    ap.add_argument("--replica-efficiency", type=float, default=1.0, help="data-parallel scaling factor (E11 measures it)")
    ap.add_argument("--calibration", default=str(ROOT / "results" / "calibration_legacy.json"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", choices=sorted(specs.QWEN25))
    ap.add_argument("--kv-gib", type=float, default=8.56)
    ap.add_argument("--no-sensitivity", action="store_true")
    a = ap.parse_args()

    raw = json.loads(Path(a.calibration).read_text())
    cal = Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})
    m = specs.QWEN25[a.model]
    kv_tokens = specs.kv_cache_tokens(a.kv_gib * specs.GiB, m)
    assumptions = (f"peak active {a.peak_active:.0%}, think {a.think_s:g} s, documents {a.doc_share:.0%} of requests "
                   f"({a.doc_reuse:.0%} shared), SLO {a.slo} ({SLOS[a.slo].describe()}), ${a.price_per_gpu_hour}/GPU-h, "
                   f"replica efficiency {a.replica_efficiency}, calibration {Path(a.calibration).name}")
    print("Assumptions:", assumptions)

    rows = [plan(cal, m, kv_tokens, e, a.peak_active, a.think_s, a.doc_share, a.doc_reuse, SLOS[a.slo],
                 a.price_per_gpu_hour, a.replica_efficiency) for e in a.employees]
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    show = df[["employees", "active_at_peak", "users_per_gpu", "gpus", "usd_per_hour", "usd_per_M_output_tokens"]].copy()
    show.columns = ["Employees", "Active at peak", "Users per T4", "T4s needed", "USD / hour", "USD / M output tokens"]
    write_table(show.round(2), "t9_fleet_plan", "Fleet plan. " + assumptions)

    if a.no_sensitivity:
        return
    # Which assumption moves the answer? One factor at a time around the base case, 1,000 employees.
    base = dict(peak_active=a.peak_active, think_s=a.think_s, doc_share=a.doc_share, doc_reuse=a.doc_reuse, slo=a.slo)
    variations = [("doc_share", [0.0, 0.2, 0.5]), ("doc_reuse", [0.0, 0.5, 1.0]), ("think_s", [10.0, 30.0, 60.0]),
                  ("slo", ["strict", "relaxed"])]
    sens = []
    for key, values in variations:
        for v in values:
            p = {**base, key: v}
            r = plan(cal, m, kv_tokens, 1000, p["peak_active"], p["think_s"], p["doc_share"], p["doc_reuse"],
                     SLOS[p["slo"]], a.price_per_gpu_hour, a.replica_efficiency)
            label = {"doc_share": "Document share of requests", "doc_reuse": "Share of documents that are shared",
                     "think_s": "Mean think time (s)", "slo": "SLO"}[key]
            shown = f"{v:.0%}" if key in ("doc_share", "doc_reuse") else v
            sens.append({"Varied": label, "Value": shown, "Users per T4": r["users_per_gpu"], "T4s for 1,000 employees": r["gpus"],
                         "USD / hour": round(r["usd_per_hour"], 2)})
            print(sens[-1])
    write_table(pd.DataFrame(sens), "t10_fleet_sensitivity",
                "Sensitivity of the 1,000-employee plan to one assumption at a time (others at base values)")

    # Figure: GPUs needed vs organisation size for three workload mixes.
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for share, color, mk, lab in [(0.0, BLUE, "o", "Chat only"), (0.2, ORANGE, "s", "20% document Q&A"),
                                  (0.5, AQUA, "^", "50% document Q&A")]:
        g = [plan(cal, m, kv_tokens, e, a.peak_active, a.think_s, share, a.doc_reuse, SLOS[a.slo],
                  a.price_per_gpu_hour, a.replica_efficiency)["gpus"] for e in a.employees]
        ax.plot(a.employees, g, color=color, marker=mk, label=lab)
        ax.annotate(f"{g[-1]}", (a.employees[-1], g[-1]), textcoords="offset points", xytext=(6, -3), fontsize=7, color=INK2)
    ax.set(xscale="log", xlabel="Employees", ylabel=f"T4 GPUs needed ({a.slo} SLO)",
           title="Fleet size depends on the document share, not just headcount")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.03, 0.66, f"assumes {a.peak_active:.0%} active at peak, {a.think_s:g} s think time,\n"
            f"{a.doc_reuse:.0%} of documents shared, {a.slo} SLO", transform=ax.transAxes, ha="left", va="top",
            fontsize=7, color=INK2)
    ax.title.set_color(INK)
    save(fig, "f8_fleet_plan")


if __name__ == "__main__":
    main()
