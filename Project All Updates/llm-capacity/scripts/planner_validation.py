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

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import slo  # noqa: E402
from capbench.model import Calibration  # noqa: E402
from capbench.simulator import Workload, simulate_closed_loop  # noqa: E402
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


def predict(platform: str, think_s: float) -> pd.DataFrame:
    cal = load_cal(PLATFORMS[platform]["calibration"])
    rows = []
    for share in SHARES:
        for n in PLATFORMS[platform]["levels"]:
            s = simulate_closed_loop(cal.engine(), mix(share, think_s), n, True, n_requests=max(600, 8 * n),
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
    a = ap.parse_args()
    pred_dir = ROOT / "results" / "predictions"
    if a.action == "predict":
        p = predict(a.platform, a.think_s)
        out = pred_dir / f"frozen_{time.strftime('%Y%m%dT%H%M%S')}_planner_mix_{a.platform}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        p.to_csv(out, index=False)
        print(p.round(3).to_string(index=False))
        for share, g in p.groupby("doc_share"):
            print(f"doc share {share:.0%}: predicted capacity {capacities(g)}")
        print(f"frozen -> {out}")
        return
    frozen = sorted(pred_dir.glob(f"frozen_*_planner_mix_{a.platform}.csv"))
    if not frozen:
        sys.exit("no frozen prediction; run `predict` before the experiment")
    p = pd.read_csv(frozen[0])  # the EARLIEST frozen prediction is the one that counts
    rows, caps = [], []
    for share in SHARES:
        reps = sorted((PLATFORMS[a.platform]["runs"] / f"doc{int(100 * share)}").glob("rep*/levels.csv"))
        if not reps:
            continue
        m = (pd.concat([pd.read_csv(f) for f in reps]).groupby("level_value", as_index=False).mean(numeric_only=True)
             .rename(columns={"level_value": "concurrency"}))  # mean over repeats
        g = p[p.doc_share == share]
        for _, r in m.iterrows():
            q = g[g.concurrency == r.concurrency].iloc[0]
            rows.append({"Doc share": f"{share:.0%}", "Users": int(r.concurrency),
                         "req/s meas": round(r.req_per_s, 2), "req/s pred": round(q.req_per_s, 2),
                         "TTFT p95 meas": round(r.ttft_p95, 2), "TTFT p95 pred": round(q.ttft_p95, 2),
                         "TPOT meas": round(r.tpot_mean_ms, 1), "TPOT pred": round(q.tpot_mean_ms, 1)})
        cm, cp = capacities(m), capacities(g)
        caps.append({"Doc share": f"{share:.0%}", "Strict, measured": cm["strict"], "Strict, predicted": cp["strict"],
                     "Relaxed, measured": cm["relaxed"], "Relaxed, predicted": cp["relaxed"]})
    t = pd.DataFrame(rows)
    c = pd.DataFrame(caps)
    print(t.to_string(index=False))
    print(c.to_string(index=False))
    write_table(c, f"t15_planner_validation_{a.platform}",
                f"Fleet planner vs measurement ({a.platform}): users within SLO as the document share changes "
                f"(predictions frozen before the runs: {frozen[0].name})")
    write_table(t, f"t15b_planner_levels_{a.platform}", f"Per-level predicted vs measured ({a.platform})")


if __name__ == "__main__":
    main()
