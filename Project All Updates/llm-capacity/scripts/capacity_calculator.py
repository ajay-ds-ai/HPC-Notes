#!/usr/bin/env python3
"""Capacity calculator: how many users can one GPU serve for a given workload and SLO?

It reports two ceilings and takes the lower one, because they answer different questions:
  * memory ceiling  - how many sequences' KV caches fit (first principles, exact for vLLM);
  * latency ceiling - how many users the calibrated engine model can serve inside the SLO
                      (iteration-level simulation of continuous batching, closed loop).

    python scripts/capacity_calculator.py --prompt-tokens 1400 --output-tokens 100
    python scripts/capacity_calculator.py --prompt-tokens 1500 --output-tokens 60 --shared-prefix 1480 --reuse 0.5
    python scripts/capacity_calculator.py --prompt-tokens 300 --output-tokens 200 --think-s 10 --slo relaxed

Calibration defaults to results/calibration_legacy.json (Qwen2.5-1.5B on a T4). Recalibrate with
new data before using it for another model or GPU; the memory ceiling needs only --model/--kv-gib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench import slo, specs  # noqa: E402
from capbench.model import Calibration  # noqa: E402
from capbench.simulator import Workload, simulate_closed_loop  # noqa: E402

SLOS = {s.name: s for s in slo.ALL_SLOS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--output-tokens", type=int, required=True)
    ap.add_argument("--shared-prefix", type=int, default=0, help="tokens shared across requests")
    ap.add_argument("--reuse", type=float, default=1.0, help="share of requests that carry the shared prefix")
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--think-s", type=float, default=0.0, help="mean user think time between requests")
    ap.add_argument("--slo", choices=sorted(SLOS), default="p95<=10s")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", choices=sorted(specs.QWEN25))
    ap.add_argument("--kv-gib", type=float, default=8.56, help="KV-cache memory vLLM reports at start-up")
    ap.add_argument("--calibration", default=str(ROOT / "results" / "calibration_legacy.json"))
    ap.add_argument("--max-users", type=int, default=256)
    a = ap.parse_args()

    m = specs.QWEN25[a.model]
    kv_tokens = specs.kv_cache_tokens(a.kv_gib * specs.GiB, m)
    per_seq = a.prompt_tokens + a.output_tokens
    shared_blocks = (a.shared_prefix // 16) * 16 if not a.no_prefix_caching else 0
    mem_users = (kv_tokens - shared_blocks) // max(per_seq - int(a.reuse * shared_blocks), 1)

    cal = Calibration(**{k: v for k, v in json.loads(Path(a.calibration).read_text()).items()})
    w = Workload(a.prompt_tokens, a.output_tokens, 0.25 * a.output_tokens, a.shared_prefix, a.reuse, a.think_s)
    grid, n = [], 1
    while n <= a.max_users:
        grid.append(n)
        n = n + 1 if n < 8 else int(n * 1.25)
    rows = [simulate_closed_loop(cal.engine(), w, n, not a.no_prefix_caching, n_requests=max(200, 3 * n),
                                 measure="steady").summary() for n in grid]
    d = pd.DataFrame(rows)
    target = SLOS[a.slo]
    users, how = slo.capacity(d, target)

    print(f"Model {a.model}; workload {a.prompt_tokens} in / {a.output_tokens} out tokens; "
          f"shared prefix {a.shared_prefix} (reuse {a.reuse:.0%}); think {a.think_s:g} s")
    print(f"SLO '{a.slo}': {target.describe()}\n")
    print(d[["concurrency", "req_per_s", "ttft_p95", "tpot_mean_ms", "lat_p50", "lat_p95"]].round(3).to_string(index=False))
    print(f"\nMemory ceiling : {mem_users:,} concurrent sequences ({kv_tokens:,} KV tokens / {per_seq} per sequence)")
    print(f"Latency ceiling: {slo.format_capacity(users, how)} users ({how})")
    binding = "latency" if users < mem_users else "memory"
    print(f"=> Capacity ~ {min(users, mem_users):.0f} users per GPU; the binding constraint is {binding}.")
    print("Model error on held-out runs was 4-15% (throughput) - quote capacity with that margin.")


if __name__ == "__main__":
    main()
