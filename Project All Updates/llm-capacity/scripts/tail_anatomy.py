#!/usr/bin/env python3
"""F2: decompose typical vs tail latency into first-token time, steady decode and stalls.

    python scripts/tail_anatomy.py        # T4 runs from E0 and E2 (and E4 once it exists)

Writes results/tables/t16_tail_anatomy.* and results/figures/f12_tail_anatomy.{png,pdf}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from capbench import anatomy, stats  # noqa: E402
from make_report_assets import BLUE, INK, ORANGE, YELLOW, save, write_table  # noqa: E402

CASES = [  # (label, experiment, config, level)
    ("Same doc, cache ON, 32 users", "E0_repro", "cacheON-reuse100", 32),
    ("Same doc, cache OFF, 32 users", "E0_repro", "cacheOFF-reuse100", 32),
    ("Unique docs, 8 users", "E2_baseline_ladder", "vllm-doc", 8),
    ("Chat, 32 users", "E2_baseline_ladder", "vllm-chat", 32),
] + [(f"Unique+shared docs, budget {b}, 16 users", "E4_chunked_prefill", f"mbt{b}", 16) for b in (512, 2048, 8192)]


def window_requests(run_dir: Path, level_value: float) -> pd.DataFrame:
    req = stats.load_requests(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    m = next(x for x in man["levels_meta"] if x["level_value"] == level_value)
    w0 = m["level_start"] + m["warmup_s"]
    return req[(req.level == m["level"]) & (req.t_send >= w0) & (req.t_send < w0 + m["measure_s"])]


def main():
    rows, profiles = [], []
    for label, exp, cfg, level in CASES:
        reps = sorted((ROOT / "results" / "runs" / exp / cfg).glob("rep*"))
        if not reps:
            continue
        parts = pd.concat([anatomy.decompose(window_requests(r, level)) for r in reps], ignore_index=True)
        prof = anatomy.tail_profile(parts)
        prof.insert(0, "case", label)
        profiles.append(prof)
        itl_all = parts.itl_median.median() if "itl_median" in parts else np.nan
        tail = prof.iloc[1]
        rows.append({"Case": label, "Requests": len(parts), "p95 latency (s)": round(parts.latency.quantile(0.95), 2),
                     "Tail: first token (s)": round(tail.ttft, 2), "Tail: steady decode (s)": round(tail.steady, 2),
                     "Tail: stalls (s)": round(tail.stalls, 2), "Stalls per tail request": round(tail.stalls_per_req, 1),
                     "Median gap (ms)": round(1e3 * itl_all, 1)})
    if not rows:
        sys.exit("no runs found")
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    write_table(t, "t16_tail_anatomy", "What the p95 request is made of: first-token time, steady decode and stalls "
                f"(gaps above {anatomy.STALL_FACTOR:g}x the request's median inter-token gap)")
    prof = pd.concat(profiles, ignore_index=True)
    prof.to_csv(ROOT / "results" / "tail_anatomy_profiles.csv", index=False)

    cases = prof.case.unique()
    fig, ax = plt.subplots(figsize=(7.4, 0.55 * 2 * len(cases) + 0.8))
    y, labels = 0, []
    for case in cases:
        for _, r in prof[prof.case == case].iterrows():
            left = 0
            for part, color in (("ttft", BLUE), ("steady", ORANGE), ("stalls", YELLOW)):
                ax.barh(y, r[part], left=left, color=color, edgecolor="white", linewidth=1,
                        label={"ttft": "first token (queue + prefill)", "steady": "steady decode",
                               "stalls": "stalls (someone else's prefill)"}[part] if y == 0 else None)
                left += r[part]
            ax.text(left + 0.1, y, f"{left:.1f} s", va="center", fontsize=7, color=INK)
            labels.append(f"{case} - {r.group}")
            y += 1
        y += 0.5
    ax.set_yticks([i + (i // 2) * 0.5 for i in range(len(labels))], labels, fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="Mean latency of the group (s)", title="What makes a slow request slow (T4, vLLM)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "f12_tail_anatomy")


if __name__ == "__main__":
    main()
