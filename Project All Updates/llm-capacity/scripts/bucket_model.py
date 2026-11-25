#!/usr/bin/env python3
"""N10b: when do batch buckets pay? Decode step time t(b, L) of our CUDA-graph decoder, and a two-term model.

Every row of a static-cache decode step attends over all L cache columns (masked), so
        t(b, L) = t0 + d * L + b * (c0 + c1 * L)
t0: weight streaming and fixed per-step costs; d: per-step cost that grows with the cache length whatever the
batch (a first fit without it gave a negative per-row cost: even one row got slower with L); c0: per-row work
independent of the cache; c1: per-row, per-column cost. Batch buckets save t(16, L) - t(b, L) at b occupied rows.

    python scripts/bucket_model.py --out results/local_rtx3050ti/bucket_model.csv
Prints the fit and the predicted single-user / 4-user gain of buckets at each L.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "servers"))

from graph_decoder import GraphDecoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--lengths", default="512,1024,2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    rows = []
    for L in (int(x) for x in a.lengths.split(",")):
        dec = GraphDecoder(model, L, buckets=(1, 2, 4, 8, 16), capture=True, lengths=(L,))
        for b in (1, 2, 4, 8, 16):
            enc = tok(["Explain why decode is memory-bound."] * b, return_tensors="pt", padding=True).to("cuda")
            key, logits = dec.prefill(enc.input_ids, enc.attention_mask, needed_len=L)
            t = logits.argmax(-1)
            for _ in range(5):
                t = dec.decode(key, t).argmax(-1)
            ts = []
            for _ in range(30):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                t = dec.decode(key, t).argmax(-1)
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1))
            rows.append({"L": L, "b": b, "step_ms": statistics.median(ts)})
            print(rows[-1], flush=True)
        del dec
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    X = np.stack([np.ones(len(df)), df.L, df.b, df.b * df.L], axis=1)
    (t0, d, c0, c1), *_ = np.linalg.lstsq(X, df.step_ms.to_numpy(), rcond=None)
    df["fit_ms"] = t0 + d * df.L + df.b * c0 + df.b * df.L * c1
    df["device"] = torch.cuda.get_device_name()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"fit: t0 = {t0:.3f} ms, d = {1e3 * d:.3f} us/column, c0 = {1e3 * c0:.2f} us/row, "
          f"c1 = {1e6 * c1:.2f} ns/(row*column); max |error| {np.abs(df.fit_ms - df.step_ms).max():.2f} ms")
    for L in sorted(df.L.unique()):
        full = t0 + d * L + 16 * (c0 + c1 * L)
        for b in (1, 4):
            print(f"L = {L}: bucket gain at {b} active: model {100 * (1 - (t0 + d * L + b * (c0 + c1 * L)) / full):.0f}%, "
                  f"measured {100 * (1 - df[(df.L == L) & (df.b == b)].step_ms.iloc[0] / df[(df.L == L) & (df.b == 16)].step_ms.iloc[0]):.0f}%")


if __name__ == "__main__":
    main()
