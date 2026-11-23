#!/usr/bin/env python3
"""F1 diagnosis chain on the laptop: one variable at a time, what limits served chat at 128 and 256 users?

The last two rows settle it: the offline engine (no HTTP, no client, no API server) collapses at batch 256 too
once the repetition penalty is on, so the limit is in the GPU engine, not the CPU front end.

    python scripts/frontend_diagnosis.py     # -> results/tables/t18_frontend_diagnosis.*

Rows: the original L14 run; L14b (same load, quiet machine); L14c (2 API-server processes); L14d (no
repetition penalty inherited from the model's generation_config.json); and the bare engine
(scripts/offline_decode.py: no HTTP, no client, no penalty). Iteration time = running streams / generated
tokens per second (vLLM counters, measurement windows only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench.telemetry import level_cpu  # noqa: E402
from fit_frontend import observations  # noqa: E402
from make_report_assets import write_table  # noqa: E402

RUNS = ROOT / "results" / "local_rtx3050ti" / "runs"
CASES = [("L14: as first run", "L14_planner_mix/doc0/rep0"),
         ("L14b: quiet machine", "L14b_quiet/doc0/rep0"),
         ("L14c: + 2 API servers", "L14c_api_servers/doc0-asc2/rep0"),
         ("L14d: no inherited penalty", "L14d_no_penalty/doc0-nopenalty/rep0"),
         ("L14e: penalty, our sparse kernel", "L14e_sparse_penalty/doc0-sparse/rep0")]


def main():
    rows = []
    for label, d in CASES:
        p = RUNS / d
        if not (p / "levels.csv").exists():
            continue
        lv = pd.read_csv(p / "levels.csv").set_index("level_value")
        ob = observations(p).groupby("level")[["n", "step_s"]].mean()
        cpu = level_cpu(p).set_index("level") if (p / "cpu.csv").exists() else None
        row = {"Case": label}
        for users in (128, 256):
            row[f"req/s @{users}"] = round(lv.loc[users, "req_per_s"], 2)
            row[f"ms/iter @{users} (n)"] = f"{1e3 * ob.loc[users, 'step_s']:.0f} ({ob.loc[users, 'n']:.0f})"
        busiest = cpu.loc[lv.loc[256, "level"], "cpu_busiest_core_pct"] if cpu is not None else float("nan")
        row["Busiest core @256 (%)"] = "-" if pd.isna(busiest) else round(busiest)
        rows.append(row)
    for label, f in (("Offline engine, no penalty", "offline_decode.csv"),
                     ("Offline engine, penalty 1.1", "offline_decode_penalty.csv"),
                     ("Offline engine, penalty 1.1, our kernel", "offline_decode_penalty_sparse.csv")):
        off = ROOT / "results" / "local_rtx3050ti" / f
        if off.exists():
            o = pd.read_csv(off).set_index("batch")
            rows.append({"Case": label + " (batch = n)", "req/s @128": "-",
                         "ms/iter @128 (n)": f"{o.loc[128, 'step_ms']:.0f} (128)", "req/s @256": "-",
                         "ms/iter @256 (n)": f"{o.loc[256, 'step_ms']:.0f} (256)", "Busiest core @256 (%)": "-"})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    write_table(t, "t18_frontend_diagnosis", "Why served chat collapses on the laptop, one variable at a time "
                "(0.5B, vLLM 0.19; n = running streams)")


if __name__ == "__main__":
    main()
