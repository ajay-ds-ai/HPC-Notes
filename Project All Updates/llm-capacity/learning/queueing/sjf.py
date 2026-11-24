#!/usr/bin/env python3
"""N9: shortest-job-first vs first-come-first-served for LLM serving (queueing theory meets the scheduler).

With vLLM capped at 8 running requests, requests queue for a slot. Answers are 16-256 tokens (uniform), so service
times vary 16x. Non-preemptive SJF (vLLM --scheduling-policy priority, priority = known answer length) should cut
the MEAN wait (Kleinrock: serving short jobs first minimises mean waiting among non-preemptive orders) but push the
longest answers back, so the p95 of the long class gets worse (starvation risk).

    python learning/queueing/sjf.py predict          # simulator, laptop calibration -> frozen CSV (before the runs)
    python learning/queueing/sjf.py compare          # measured L16 runs vs the frozen prediction
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench.model import Calibration  # noqa: E402
from capbench.simulator import EngineParams, Workload, simulate_closed_loop  # noqa: E402

CAL = ROOT / "results" / "local_rtx3050ti" / "calibration_RTX3050TiLaptop.json"
RUNS = ROOT / "results" / "local_rtx3050ti" / "runs" / "L16_sjf"
LEVELS = (16, 32, 64)
SHORT, LONG = 64, 192  # answer-length classes: <= 64 tokens, >= 192 tokens


def stats(lat, ttft, out):
    s, lg = out <= SHORT, out >= LONG
    return {"lat_mean": float(np.mean(lat)), "lat_p50": float(np.median(lat)), "lat_p95": float(np.percentile(lat, 95)),
            "ttft_mean": float(np.mean(ttft)), "ttft_p95": float(np.percentile(ttft, 95)),
            "short_lat_mean": float(np.mean(lat[s])), "long_lat_mean": float(np.mean(lat[lg])),
            "long_lat_p95": float(np.percentile(lat[lg], 95))}


def predict():
    raw = json.loads(CAL.read_text())
    cal = Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})
    p = EngineParams(**{**cal.engine().__dict__, "max_num_seqs": 8})
    w = Workload(56, 136, (256 - 16) / math.sqrt(12), 20, 1.0)
    rows = []
    for policy in ("fcfs", "sjf"):
        for n in LEVELS:
            r = simulate_closed_loop(p, w, n, True, n_requests=max(800, 20 * n), warmup_requests=2 * n, policy=policy)
            rows.append({"policy": policy, "users": n, "req_per_s": r.throughput_rps,
                         **stats(r.latency, r.ttft, r.extra["out_tokens"])})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "predictions" / f"frozen_{time.strftime('%Y%m%dT%H%M%S')}_sjf_laptop.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"frozen -> {out.name}")


def compare():
    from capbench import stats as cstats
    frozen = sorted((ROOT / "results" / "predictions").glob("frozen_*_sjf_laptop.csv"))
    p = pd.read_csv(frozen[0])
    rows = []
    for policy in ("fcfs", "sjf"):
        rep = RUNS / policy / "rep0"
        req = cstats.load_requests(rep)
        man = json.loads((rep / "manifest.json").read_text())
        for m in man["levels_meta"]:
            w0 = m["level_start"] + m["warmup_s"]
            sel = req[(req.level == m["level"]) & (req.t_send >= w0) & (req.t_send < w0 + m["measure_s"]) & req.ok]
            meas = stats(sel.latency.to_numpy(), sel.ttft.to_numpy(), sel.output_tokens.to_numpy())
            q = p[(p.policy == policy) & (p.users == m["level_value"])].iloc[0]
            rows.append({"Policy": policy.upper(), "Users": int(m["level_value"]),
                         **{f"{k} meas": round(v, 2) for k, v in meas.items() if k in ("lat_mean", "lat_p95", "short_lat_mean", "long_lat_p95")},
                         **{f"{k} pred": round(q[k], 2) for k in ("lat_mean", "lat_p95", "short_lat_mean", "long_lat_p95")}})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    from make_report_assets import write_table
    write_table(t, "t25_sjf", f"Shortest-job-first vs FCFS on the laptop (vLLM capped at 8 running requests; "
                f"prediction frozen: {frozen[0].name})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["predict", "compare"])
    predict() if ap.parse_args().action == "predict" else compare()
