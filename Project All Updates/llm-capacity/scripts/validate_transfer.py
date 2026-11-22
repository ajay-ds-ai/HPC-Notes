#!/usr/bin/env python3
"""Calibrate on one platform's microbenchmarks only, freeze, then predict its held-out load tests.

    python scripts/validate_transfer.py --results results/local_rtx3050ti --gpu RTX3050TiLaptop \
        --model Qwen/Qwen2.5-0.5B-Instruct --holdout L3_prefix_reuse L7_cuda_graphs
    python scripts/validate_transfer.py --results results --gpu T4 --holdout E3_prefix_reuse E4_chunked_prefill

Writes <results>/calibration_<gpu>.json (frozen, timestamped) and <results>/validation_<gpu>.csv,
and prints median absolute % error per held-out config.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capbench import calibrate_runs, specs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--gpu", required=True, choices=sorted(specs.GPUS))
    ap.add_argument("--model", required=True, choices=sorted(specs.QWEN25))
    ap.add_argument("--prefill-exp", default=None, help="default: L1_calib_prefill or E1_calib_prefill")
    ap.add_argument("--decode-exp", default=None)
    ap.add_argument("--holdout", nargs="+", required=True)
    ap.add_argument("--exclude-configs", nargs="*", default=[], help="held-out configs the model does not cover (e.g. eager)")
    a = ap.parse_args()
    res = Path(a.results)
    pre = a.prefill_exp or ("L1_calib_prefill" if (res / "runs" / "L1_calib_prefill").exists() else "E1_calib_prefill")
    dec = a.decode_exp or pre.replace("prefill", "decode")
    m, g = specs.QWEN25[a.model], specs.GPUS[a.gpu]
    pf, dc = calibrate_runs.load_runs(res, pre), calibrate_runs.load_runs(res, dec)
    if pf.empty or dc.empty:
        sys.exit(f"calibration runs missing: {pre} has {len(pf)} rows, {dec} has {len(dc)} rows")

    tw_floor = m.weight_bytes_read_per_decode_step() / g.mem_bw_bytes
    c1_floor = 2 * m.params_non_embedding / g.peak_fp16_tensor_flops
    cal = calibrate_runs.fit(pf, dc, tw_floor, c1_floor)
    frozen = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": a.gpu, "model": a.model,
              "fitted_on": [pre, dec], **cal.as_dict(),
              "interpretation": {
                  "linear_TFLOPs": 2 * m.params_non_embedding / cal.prefill_per_token_s / 1e12,
                  "linear_pct_of_peak": 100 * c1_floor / cal.prefill_per_token_s,
                  "t_w_ms": 1e3 * cal.weight_stream_s, "t_w_floor_ms": 1e3 * tw_floor,
                  "kv_read_GBps": m.kv_bytes_per_token() / cal.decode_per_ctx_token_s / 1e9 if cal.decode_per_ctx_token_s else None,
                  "attention_share_at_1500": cal.prefill_per_token_ctx_s * 1500**2 / 2 / cal.prefill_time_s(1500)}}
    (res / f"calibration_{a.gpu}.json").write_text(json.dumps(frozen, indent=2))
    print(json.dumps(frozen, indent=2))

    import pandas as pd
    held = pd.concat([calibrate_runs.load_runs(res, e) for e in a.holdout], ignore_index=True)
    held = held[~held.config.isin(a.exclude_configs)]
    v = calibrate_runs.predict(cal, held)
    v.to_csv(res / f"validation_{a.gpu}.csv", index=False)
    cols = ["rps_err_pct", "lat_p50_err_pct", "ttft_p50_err_pct", "tpot_err_pct"]
    print("\nMedian absolute % error on held-out runs (never used for fitting):")
    print(v.groupby("config")[cols].apply(lambda x: x.abs().median()).round(1).to_string())
    print("\nAll held-out levels:", v[cols].abs().median().round(1).to_dict())


if __name__ == "__main__":
    main()
