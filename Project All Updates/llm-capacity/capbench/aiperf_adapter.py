"""Bridge to NVIDIA AIPerf (github.com/ai-dynamo/aiperf): an independent load generator.

Why: every number in the report comes from our own harness. Re-running headline configurations with
a second, independently written tool and getting the same TTFT, ITL, throughput and tail latency is
the cheapest defence against "your harness is the bottleneck / is biased" (PROTOCOL.md M1). AIPerf
also brings trace replay (Mooncake, BurstGPT) and DistServe-style goodput.

This module only translates. AIPerf writes one JSON record per request to `profile_export.jsonl`
(with `--export-level records`, its default): metadata.request_start_ns / request_end_ns, and metrics
such as time_to_first_token, request_latency, inter_chunk_latency, input/output_sequence_length,
each `{"value": ..., "unit": ...}`. We convert those records to our requests.jsonl schema, so
capbench.stats.summarize_level, the SLO capacity, energy and plots all work unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

_TO_SECONDS = {"ms": 1e-3, "s": 1.0, "sec": 1.0, "us": 1e-6, "ns": 1e-9}


def _value(metrics: dict, key: str, seconds: bool = False):
    m = metrics.get(key)
    if m is None:
        return None
    v = m.get("value") if isinstance(m, dict) else m
    if not seconds or v is None:
        return v
    scale = _TO_SECONDS.get((m.get("unit") or "ms") if isinstance(m, dict) else "ms", 1e-3)
    return [x * scale for x in v] if isinstance(v, list) else v * scale


def convert_record(rec: dict, level: str, level_value: float, index: int) -> dict:
    """One AIPerf record -> one capbench request record."""
    md, mt, err = rec.get("metadata", {}), rec.get("metrics", {}) or {}, rec.get("error")
    t_send = md.get("request_start_ns", 0) / 1e9
    ttft = _value(mt, "time_to_first_token", seconds=True)
    latency = _value(mt, "request_latency", seconds=True)
    ok = err is None and not md.get("was_cancelled", False) and ttft is not None
    out = {
        "t_send": t_send, "ok": bool(ok), "ttft": ttft, "latency": latency,
        "output_tokens": _value(mt, "output_sequence_length") or _value(mt, "output_token_count") or 0,
        "prompt_tokens": _value(mt, "input_sequence_length"),
        "itl": _value(mt, "inter_chunk_latency", seconds=True) or [],
        "err": "" if ok else (f"{err.get('type', '')}: {err.get('message', '')}"[:200] if err else "cancelled or no tokens"),
        "level": level, "level_value": level_value, "i": index, "user": None,
        "phase": "measure" if md.get("benchmark_phase", "profiling") == "profiling" else "warmup",
        "harness": "aiperf", "x_request_id": md.get("x_request_id"),
    }
    if ok:
        out["t_first"] = t_send + ttft
        out["t_end"] = md.get("request_end_ns", 0) / 1e9 or t_send + latency
    return out


def convert_level(export_jsonl: Path, level: str, level_value: float) -> list[dict]:
    rows = []
    for i, line in enumerate(Path(export_jsonl).read_text().splitlines()):
        if line.strip():
            rows.append(convert_record(json.loads(line), level, level_value, i))
    return rows


def level_meta(rows: list[dict], level: str, level_value: float, mode: str, measure_s: float) -> dict:
    """AIPerf exports only its profiling phase, so the window starts at the first request sent."""
    start = min(r["t_send"] for r in rows) if rows else 0.0
    return {"level": level, "level_value": level_value, "mode": mode, "level_start": start,
            "warmup_s": 0.0, "measure_s": measure_s, "in_flight_mean": float("nan")}


def find_export(artifact_dir: Path) -> Path | None:
    """profile_export.jsonl by default; <prefix>.jsonl when --profile-export-prefix is used."""
    hits = sorted(Path(artifact_dir).rglob("profile_export.jsonl")) or [
        p for p in sorted(Path(artifact_dir).rglob("*.jsonl")) if not p.name.endswith(("_raw.jsonl", "telemetry.jsonl"))]
    return hits[0] if hits else None
