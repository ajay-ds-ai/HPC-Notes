#!/usr/bin/env python3
"""Write down the model's predictions for experiments that have NOT run yet (PROTOCOL.md §6, A3).

Reads configs/experiments.json, turns every (config, level) of the requested experiments into a
simulator workload (prompt length, answer length, prefix reuse, prefix caching on/off, per-iteration
token budget) and predicts steady-state throughput, latency and TTFT with the frozen calibration.
The CSV is committed before the Kaggle session starts, so the git timestamp proves the prediction
came first. Configs the model cannot represent (eager mode, another attention kernel, quantised
weights, a different model, HF servers, AIPerf) are listed as not modelled instead of guessed.

    python scripts/freeze_predictions.py --calibration results/calibration_T4.json \
        --only E3_prefix_reuse E4_chunked_prefill
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench.model import Calibration, scale_to_model  # noqa: E402
from capbench.specs import QWEN25  # noqa: E402
from capbench.simulator import EngineParams, Workload, simulate_closed_loop, simulate_open_loop  # noqa: E402
from capbench.workloads import STANDARD  # noqa: E402

PROMPT_OVERHEAD = {"chat": 56, "doc": 40}  # measured on the T4: chat template + salt + question (E2, E1)
UNMODELLED = ("--enforce-eager", "--attention-backend", "--quantization", "--kv-cache-dtype", "--tensor-parallel-size",
              "hf_baseline_server", "launch_dp.sh")


def arg(tokens, flag, default=None, cast=str):
    return cast(tokens[tokens.index(flag) + 1]) if flag in tokens else default


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", default=str(ROOT / "results" / "calibration_T4.json"))
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    a = ap.parse_args()
    raw = json.loads(Path(a.calibration).read_text())
    cal = Calibration(**{k: raw[k] for k in Calibration.__dataclass_fields__})
    m = json.loads((ROOT / "configs" / "experiments.json").read_text())
    rows = []
    for e in m["experiments"]:
        if e["id"] not in a.only:
            continue
        for cfg in e["configs"]:
            merged = {**m["defaults"], **e.get("common", {}), **cfg}
            server, load = merged["server"], shlex.split(merged["load"])
            reason = next((u for u in UNMODELLED if u in server), None)
            model = merged.get("model", a.model)
            if model != a.model and model not in QWEN25:
                reason = "different model (no architecture spec)"
            if merged.get("harness") == "aiperf":
                reason = "AIPerf harness (compared with its native twin instead)"
            spec = STANDARD.get(arg(load, "--workload"))
            if spec is None:
                reason = reason or "custom workload JSON"
            levels = [float(x) for x in arg(load, "--levels").split(",")]
            if reason:
                rows += [{"experiment": e["id"], "config": cfg["name"], "level": lv, "modelled": False, "reason": reason}
                         for lv in levels]
                continue
            osl = arg(load, "--output-tokens", spec.output_tokens, int)
            reuse = arg(load, "--reuse", spec.reuse, float)
            prompt = (spec.input_tokens if spec.kind == "doc" else 0) + PROMPT_OVERHEAD[spec.kind]
            shared = prompt - PROMPT_OVERHEAD["doc"] if spec.kind == "doc" and reuse > 0 else 20
            w = Workload(prompt, osl, 0.0 if not spec.output_tokens_min else (osl - spec.output_tokens_min) / 3.46,
                         shared, reuse if spec.kind == "doc" else 1.0)
            # Another model size on the same GPU: scale the calibration by architecture (H10).
            p = (cal if model == a.model else scale_to_model(cal, QWEN25[a.model], QWEN25[model])).engine()
            budget = arg(shlex.split(server), "--max-num-batched-tokens", p.max_num_batched_tokens, int)
            seqs = arg(shlex.split(server), "--max-num-seqs", p.max_num_seqs, int)
            p = EngineParams(**{**p.__dict__, "max_num_batched_tokens": budget, "max_num_seqs": seqs})
            caching = "--no-enable-prefix-caching" not in server
            for lv in levels:
                if arg(load, "--mode", "closed") == "open":
                    # Open loop: the mean of 5 arrival seeds (bursty gamma arrivals are noisy in one window).
                    runs = [simulate_open_loop(p, w, lv, caching, arrival=arg(load, "--arrival", "poisson"),
                                               cv=arg(load, "--cv", 2.0, float), warmup_s=arg(load, "--warmup-s", 15.0, float),
                                               measure_s=arg(load, "--measure-s", 60.0, float), seed=k).summary()
                            for k in range(5)]
                    s = {key: float(pd.Series([r[key] for r in runs]).mean()) for key in runs[0]}
                else:
                    s = simulate_closed_loop(p, w, int(lv), caching, n_requests=max(300, 6 * int(lv)), measure="steady").summary()
                rows.append({"experiment": e["id"], "config": cfg["name"], "level": lv, "modelled": True, "reason": "",
                             "pred_req_per_s": s["req_per_s"], "pred_lat_p50": s["lat_p50"], "pred_lat_p95": s["lat_p95"],
                             "pred_ttft_p50": s["ttft_p50"], "pred_ttft_p95": s["ttft_p95"], "pred_tpot_ms": s["tpot_mean_ms"]})
    df = pd.DataFrame(rows)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    out = ROOT / "results" / "predictions" / f"frozen_{stamp}_{'_'.join(a.only)[:80]}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"frozen {df.modelled.sum()} modelled and {(~df.modelled).sum()} unmodelled config-levels -> {out}")
    print(df[df.modelled].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
