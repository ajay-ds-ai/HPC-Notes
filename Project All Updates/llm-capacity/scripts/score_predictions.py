#!/usr/bin/env python3
"""Score frozen predictions (results/predictions/frozen_*.csv) against the measured repeat means.

A prediction counts as BLIND only if every repeat of that config started after the prediction file was
written (RUNLOG.csv start time vs the timestamp in the file name, both converted to UTC); configs that had
already been measured are scored but reported separately, never mixed into the blind error.

    python scripts/score_predictions.py results/predictions/frozen_20261122T180211_*.csv

Writes results/tables/t17_prediction_scores.* (median absolute % error per experiment and metric) and
results/prediction_scores_detail.csv (every config-level).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_report_assets import write_table  # noqa: E402

METRICS = {"req_per_s": ("pred_req_per_s", "Throughput"), "lat_p95": ("pred_lat_p95", "p95 latency"),
           "ttft_p95": ("pred_ttft_p95", "p95 TTFT"), "tpot_mean_ms": ("pred_tpot_ms", "TPOT")}


def frozen_at(path: Path) -> pd.Timestamp:
    stamp = path.name.split("_")[1]  # local time of the machine that froze it
    local = datetime.strptime(stamp, "%Y%m%dT%H%M%S").astimezone()
    return pd.Timestamp(local.astimezone(timezone.utc)).tz_localize(None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frozen", nargs="+")
    a = ap.parse_args()
    runlog = pd.read_csv(ROOT / "results" / "RUNLOG.csv")
    runlog["utc"] = pd.to_datetime(runlog.utc.str.replace("Z", ""), format="mixed")
    detail = []
    for f in map(Path, a.frozen):
        t0 = frozen_at(f)
        p = pd.read_csv(f)
        if "modelled" not in p:  # other frozen formats (e.g. Kingman) are scored by their own scripts
            continue
        p = p[p.modelled]
        for exp, g in p.groupby("experiment"):
            summ = ROOT / "results" / "tables" / f"{exp}_summary.csv"
            if not summ.exists():
                continue
            m = pd.read_csv(summ).rename(columns={"level_value": "level"})
            j = g.merge(m, on=["config", "level"])
            ok = runlog[(runlog.experiment == exp) & (runlog.status == "ok")].groupby("config").utc.min()
            j["blind"] = j.config.map(lambda c: bool(c in ok and ok[c] > t0))
            for col, (pcol, _) in METRICS.items():
                j[f"ape_{col}"] = (100 * (j[pcol] - j[col]).abs() / j[col]).round(1)
            j["frozen_file"] = f.name
            detail.append(j)
    if not detail:
        sys.exit("nothing to score: no summaries for the frozen experiments (run analyze_runs.py first)")
    d = pd.concat(detail, ignore_index=True)
    d.to_csv(ROOT / "results" / "prediction_scores_detail.csv", index=False)
    rows = []
    for (exp, blind), g in d.groupby(["experiment", "blind"]):
        rows.append({"Experiment": exp, "Blind": "yes" if blind else "no (measured before freezing)",
                     "Config-levels": len(g),
                     **{f"{label} MdAPE (%)": round(g[f"ape_{col}"].median(), 1) for col, (_, label) in METRICS.items()}})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    write_table(t, "t17_prediction_scores", "Frozen predictions vs measurement (T4): median absolute % error per experiment; "
                "blind = every repeat ran after the prediction was committed")


if __name__ == "__main__":
    main()
