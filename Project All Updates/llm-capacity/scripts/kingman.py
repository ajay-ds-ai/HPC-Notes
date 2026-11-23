#!/usr/bin/env python3
"""L2: what burstiness costs, from Kingman's formula (G/G/1 heavy-traffic approximation), tested on E8.

    Wq ~= (ca^2 + cs^2) / 2  *  rho / (1 - rho)  *  s          (Kingman 1961)

ca, cs: coefficients of variation of inter-arrival and service times; s: mean service time; rho = lambda * s.
The T4 serving long documents is treated as ONE queue in front of the prefill-bound GPU:
  s    = 1 / mu, mu = the measured saturated throughput of the same workload in a closed-loop test
         (E3 ON-reuse50: USL X_max 2.24 req/s; the last measured point 2.06 gives the sensitivity range)
  cs^2 from the calibration's prefill times: half the requests hit the cached shared document
       (~40 tokens to compute), half are unique (~1,540 tokens) -> a strongly bimodal service time
  ca^2 = 1 for Poisson arrivals, cv^2 = 9 for the loadgen's gamma arrivals with CV 3
The robust prediction is the RATIO bursty/Poisson waiting at equal load, (9 + cs^2) / (1 + cs^2): it does not
depend on mu. Absolute waits blow up as rho -> 1 and are very sensitive to mu there (part of the lesson).
Kingman assumes a single server; a batching engine is not one, so where it fails is also informative.

    python scripts/kingman.py predict     # BEFORE fetching E8: writes results/predictions/frozen_*_kingman_E8.csv
    python scripts/kingman.py compare     # after: measured mean wait = mean TTFT - mean prefill-only TTFT
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench.model import Calibration  # noqa: E402

MU_RANGE = (2.24, 2.06)  # req/s: USL asymptote and last measured closed-loop point of E3 ON-reuse50
RATES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
CA2 = {"poisson": 1.0, "bursty-cv3": 9.0}
PROMPT, SHARED, REUSE = 1540, 1500, 0.5


def service_stats(cal: Calibration) -> dict:
    unique = cal.prefill_time_s(PROMPT)
    cached = cal.prefill_time_s(PROMPT, cached=(SHARED // 16) * 16)
    mean = REUSE * cached + (1 - REUSE) * unique
    var = REUSE * (cached - mean) ** 2 + (1 - REUSE) * (unique - mean) ** 2
    return {"prefill_unique_s": unique, "prefill_cached_s": cached, "prefill_mean_s": mean, "cs2": var / mean ** 2}


def kingman_wait(lam: float, mu: float, ca2: float, cs2: float) -> float:
    rho = lam / mu
    return (ca2 + cs2) / 2 * rho / (1 - rho) / mu if rho < 1 else float("inf")


def load_cal() -> Calibration:
    raw = json.loads((ROOT / "results" / "calibration_T4.json").read_text())
    return Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})


def predict():
    st = service_stats(load_cal())
    rows = []
    for arrival, ca2 in CA2.items():
        for lam in RATES:
            w = [kingman_wait(lam, mu, ca2, st["cs2"]) for mu in MU_RANGE]
            rows.append({"config": arrival, "rate": lam, "rho": lam / MU_RANGE[0], "ca2": ca2, "cs2": st["cs2"],
                         "pred_wait_s": w[0], "pred_wait_s_mu_low": w[1],
                         "pred_ttft_mean_s": st["prefill_mean_s"] + w[0]})
    p = pd.DataFrame(rows)
    ratio = (9 + st["cs2"]) / (1 + st["cs2"])
    out = ROOT / "results" / "predictions" / f"frozen_{time.strftime('%Y%m%dT%H%M%S')}_kingman_E8.csv"
    p.to_csv(out, index=False)
    print(json.dumps({k: round(v, 4) for k, v in st.items()}))
    print(p.round(3).to_string(index=False))
    print(f"predicted bursty/Poisson waiting ratio at equal load: {ratio:.2f}  -> frozen {out.name}")


def compare():
    frozen = sorted((ROOT / "results" / "predictions").glob("frozen_*_kingman_E8.csv"))
    if not frozen:
        sys.exit("no frozen Kingman prediction")
    p = pd.read_csv(frozen[0])
    from capbench import stats
    rows = []
    for arrival in CA2:
        reps = sorted((ROOT / "results" / "runs" / "E8_open_loop" / arrival).glob("rep*"))
        for lam in RATES:
            ttft = []
            for rep in reps:
                req = stats.load_requests(rep)
                man = json.loads((rep / "manifest.json").read_text())
                m = next(x for x in man["levels_meta"] if abs(x["level_value"] - lam) < 1e-9)
                w0 = m["level_start"] + m["warmup_s"]
                sel = req[(req.level == m["level"]) & (req.t_send >= w0) & (req.t_send < w0 + m["measure_s"]) & req.ok]
                ttft += sel.ttft.tolist()
            q = p[(p.config == arrival) & np.isclose(p.rate, lam)].iloc[0]
            meas = float(np.mean(ttft)) if ttft else float("nan")
            rows.append({"Arrivals": arrival, "Rate (req/s)": lam, "rho": round(q.rho, 2),
                         "TTFT mean, measured (s)": round(meas, 2), "TTFT mean, Kingman (s)": round(q.pred_ttft_mean_s, 2),
                         "Wait measured (s)": round(meas - (q.pred_ttft_mean_s - q.pred_wait_s), 2),
                         "Wait Kingman (s)": round(q.pred_wait_s, 2)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    from make_report_assets import write_table
    write_table(t, "t23_kingman", f"Kingman's formula vs measured first-token waiting on the T4 (predictions frozen: {frozen[0].name})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["predict", "compare"])
    predict() if ap.parse_args().action == "predict" else compare()
