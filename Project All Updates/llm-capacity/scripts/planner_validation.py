#!/usr/bin/env python3
"""F1: test the fleet planner's central claim (the document share decides users per GPU) on real runs.

    python scripts/planner_validation.py predict   # freeze predictions BEFORE running L14 / E14
    python scripts/planner_validation.py compare   # after the runs: predicted vs measured per level and capacity

The mixes match what capbench.loadgen sends with `--mix chat-varlen:(1-s),doc1500-reuse50:s --think-s Z`:
chat ~56 prompt tokens with answers uniform in 16-256; documents ~1,540 tokens, half of them one shared
document, 128-token answers; exponential think time Z between a user's requests.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import slo  # noqa: E402
from capbench.model import Calibration  # noqa: E402
from capbench.simulator import EngineParams, Workload, simulate_closed_loop  # noqa: E402
from make_report_assets import write_table  # noqa: E402

PLATFORMS = {
    "laptop": {"calibration": ROOT / "results" / "local_rtx3050ti" / "calibration_RTX3050TiLaptop.json",
               "runs": ROOT / "results" / "local_rtx3050ti" / "runs" / "L14_planner_mix", "levels": (16, 32, 64, 128, 256)},
    "t4": {"calibration": ROOT / "results" / "calibration_T4.json", "runs": ROOT / "results" / "runs" / "E14_planner_mix",
           "levels": (8, 16, 32, 64, 128, 256)},
}
SHARES = (0.0, 0.2, 0.5)


def mix(share: float, think_s: float) -> list[tuple[float, Workload]]:
    chat = Workload(56, 136, (256 - 16) / math.sqrt(12), 20, 1.0, think_s)
    doc = Workload(1540, 128, 0.0, 1500, 0.5, think_s)
    return [(1 - share, chat)] + ([(share, doc)] if share > 0 else [])


def load_cal(path: Path) -> Calibration:
    raw = json.loads(path.read_text())
    return Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})


def predict(platform: str, think_s: float, frontend: Path | None = None, shares=SHARES, levels=None) -> pd.DataFrame:
    cal = load_cal(PLATFORMS[platform]["calibration"])
    eng = cal.engine()
    if frontend:  # CPU serving front end fitted by scripts/fit_frontend.py
        fe = json.loads(Path(frontend).read_text())
        eng = EngineParams(**{**eng.__dict__, "frontend_per_seq_s": fe["frontend_per_seq_s"],
                              "frontend_per_seq2_s": fe["frontend_per_seq2_s"]})
    rows = []
    for share in shares:
        for n in levels or PLATFORMS[platform]["levels"]:
            s = simulate_closed_loop(eng, mix(share, think_s), n, True, n_requests=max(600, 8 * n),
                                     warmup_requests=max(2 * n, 100), measure="steady").summary()
            rows.append({"platform": platform, "doc_share": share, "concurrency": n, **{k: s[k] for k in (
                "req_per_s", "ttft_p50", "ttft_p95", "lat_p50", "lat_p95", "tpot_mean_ms")}})
    return pd.DataFrame(rows)


def capacities(df: pd.DataFrame) -> dict:
    return {s.name: slo.format_capacity(*slo.capacity(df, s)) for s in (slo.STRICT, slo.RELAXED)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["predict", "compare"])
    ap.add_argument("--platform", choices=sorted(PLATFORMS), default="laptop")
    ap.add_argument("--think-s", type=float, default=10.0)
    ap.add_argument("--frontend", help="CPU front-end fit (scripts/fit_frontend.py) to add to the GPU-only model")
    ap.add_argument("--tag", default="", help="variant name, e.g. _fe; part of the prediction file and table names")
    ap.add_argument("--runs", help="config dirs doc<share>/rep*/ (default: the platform's experiment)")
    ap.add_argument("--shares", default=",".join(str(x) for x in SHARES))
    ap.add_argument("--levels", help="comma-separated users (default: the platform's levels)")
    ap.add_argument("--posthoc", action="store_true",
                    help="the runs already exist: write posthoc_*.csv, never frozen_*.csv")
    a = ap.parse_args()
    shares = tuple(float(x) for x in a.shares.split(","))
    levels = tuple(int(x) for x in a.levels.split(",")) if a.levels else None
    pred_dir = ROOT / "results" / "predictions"
    kind = "posthoc" if a.posthoc else "frozen"
    if a.action == "predict":
        p = predict(a.platform, a.think_s, a.frontend, shares, levels)
        out = pred_dir / f"{kind}_{time.strftime('%Y%m%dT%H%M%S')}_planner_mix_{a.platform}{a.tag}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        p.to_csv(out, index=False)
        print(p.round(3).to_string(index=False))
        for share, g in p.groupby("doc_share"):
            print(f"doc share {share:.0%}: predicted capacity {capacities(g)}")
        print(f"{kind} -> {out}")
        return
    files = sorted(pred_dir.glob(f"{kind}_*_planner_mix_{a.platform}{a.tag}.csv"))
    if not files:
        sys.exit(f"no {kind} prediction; run `predict` first")
    p = pd.read_csv(files[0])  # the EARLIEST prediction is the one that counts
    runs = Path(a.runs) if a.runs else PLATFORMS[a.platform]["runs"]
    rows, caps = [], []
    for share in shares:
        reps = sorted((runs / f"doc{int(round(100 * share))}").glob("rep*/levels.csv"))
        if not reps:
            continue
        m = (pd.concat([pd.read_csv(f) for f in reps]).groupby("level_value", as_index=False).mean(numeric_only=True)
             .rename(columns={"level_value": "concurrency"}))  # mean over repeats
        g = p[np.isclose(p.doc_share, share)]
        for _, r in m.iterrows():
            q = g[g.concurrency == r.concurrency].iloc[0]
            rows.append({"Doc share": f"{share:.0%}", "Users": int(r.concurrency),
                         "req/s meas": round(r.req_per_s, 2), "req/s pred": round(q.req_per_s, 2),
                         "TTFT p95 meas": round(r.ttft_p95, 2), "TTFT p95 pred": round(q.ttft_p95, 2),
                         "TPOT meas": round(r.tpot_mean_ms, 1), "TPOT pred": round(q.tpot_mean_ms, 1)})
        cm, cp = capacities(m), capacities(g)
        caps.append({"Doc share": f"{share:.0%}", "Strict, measured": cm["strict"], "Strict, predicted": cp["strict"],
                     "Relaxed, measured": cm["relaxed"], "Relaxed, predicted": cp["relaxed"]})
    if not caps:
        sys.exit(f"no runs under {runs} yet")
    t = pd.DataFrame(rows)
    c = pd.DataFrame(caps)
    print(t.to_string(index=False))
    print(c.to_string(index=False))
    name = f"{a.platform}{a.tag}" + ("_" + runs.name if a.runs else "")
    when = "made after the runs (post hoc)" if a.posthoc else "frozen before the runs"
    write_table(c, f"t15_planner_validation_{name}",
                f"Fleet planner vs measurement ({name}): users within SLO as the document share changes "
                f"(predictions {when}: {files[0].name})")
    write_table(t, f"t15b_planner_levels_{name}", f"Per-level predicted vs measured ({name})")

if __name__ == "__main__":
    main()
