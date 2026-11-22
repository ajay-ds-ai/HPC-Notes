"""Ingest the first Kaggle smoke-test campaign (15 Nov 2026) into tidy tables.

Those runs predate the per-request harness: each CSV holds one aggregated row per concurrency
level, so they support point estimates and model validation but not confidence intervals.
Every file is annotated here with what we know about how it was produced, including the runs
that turned out to be contaminated, so the analysis never has to rediscover it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LEGACY_DIR = Path(__file__).resolve().parents[2] / "Project Exp 1" / "Kaggle Smoke test"

# Prompt lengths measured with the server's tokenizer (usage.prompt_tokens, notebook cell "usage").
PROMPT_TOKENS = {"short": 42, "shared-prefix": 519, "long": 1547, "long-unique": 1408}


@dataclass(frozen=True)
class LegacyRun:
    file: str
    workload: str
    prefix_caching: bool
    valid: bool
    note: str


LEGACY_RUNS = [
    LegacyRun("kaggle_t4_short.csv", "short", True, True, "Default server; prompts differ only by a short suffix."),
    LegacyRun("kaggle_t4_shared.csv", "shared-prefix", True, True, "519-token shared system prompt; caching ON."),
    LegacyRun("kaggle_t4_long.csv", "long", True, True,
              "Same 1,547-token document for every request; caching ON (best case for reuse)."),
    LegacyRun("kaggle_t4_longunique.csv", "long-unique", True, False,
              "CONTAMINATED: prompts were reused across levels, so levels >1 hit the prefix cache (TTFT 0.1 s)."),
    LegacyRun("kaggle_t4_longunique2.csv", "long-unique", True, True, "Fresh prompts per level (offset fix)."),
    LegacyRun("kaggle_t4_longunique_low.csv", "long-unique", True, True, "Fresh prompts per level, low concurrency."),
    LegacyRun("ablation_long_prefix_OFF.csv", "long", False, True, "Ablation: --no-enable-prefix-caching."),
    LegacyRun("ablation_long_prefix_ON.csv", "long", True, True, "Ablation: default (prefix caching ON)."),
]


def load_legacy(include_invalid: bool = False, root: Path = LEGACY_DIR) -> pd.DataFrame:
    frames = []
    for run in LEGACY_RUNS:
        if not run.valid and not include_invalid:
            continue
        df = pd.read_csv(root / run.file)
        df["run"] = Path(run.file).stem
        df["prefix_caching"] = run.prefix_caching
        df["valid"] = run.valid
        df["prompt_tokens"] = PROMPT_TOKENS[run.workload]
        # Output length was not fixed in these runs (the model stopped at EOS), so recover it.
        df["out_tokens_per_req"] = df["out_tokens_per_s"] / df["req_per_s"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


_STATS = re.compile(
    r"INFO (?P<ts>\d\d-\d\d \d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine \d+: "
    r"Avg prompt throughput: (?P<prompt_tps>[\d.]+) tokens/s, "
    r"Avg generation throughput: (?P<gen_tps>[\d.]+) tokens/s, "
    r"Running: (?P<running>\d+) reqs, Waiting: (?P<waiting>\d+) reqs, "
    r"GPU KV cache usage: (?P<kv_pct>[\d.]+)%"
    r"(?:, Prefix cache hit rate: (?P<hit_pct>[\d.]+)%)?"
)


def parse_vllm_log(path: Path) -> pd.DataFrame:
    """Engine statistics vLLM prints every 10 s: prefill/decode throughput, queue, KV usage, hit rate."""
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = _STATS.search(line)
        if m:
            rows.append(m.groupdict())
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("prompt_tps", "gen_tps", "kv_pct", "hit_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[["running", "waiting"]] = df[["running", "waiting"]].astype(int)
    df["ts"] = pd.to_datetime("2026-" + df["ts"], format="%Y-%m-%d %H:%M:%S")
    df["t_s"] = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()
    return df


def parse_server_facts(path: Path) -> dict:
    """Facts the engine reports at start-up: KV-cache size, attention backend, flags."""
    text = Path(path).read_text(errors="replace")
    facts = {}
    patterns = {
        "kv_cache_gib": r"Available KV cache memory: ([\d.]+) GiB",
        "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "max_concurrency_at_max_len": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
        "attention_backend": r"Using (\w+) attention backend",
        "vllm_version": r"version (\d+\.\d+\.\d+)",
        "prefix_caching": r"enable_prefix_caching=(\w+)",
        "chunked_prefill": r"enable_chunked_prefill=(\w+)",
        "weights_nontorch_gib": r"Actual usage is ([\d.]+) GiB for consumed memory",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            facts[key] = m.group(1).replace(",", "")
    facts["fa2_unsupported"] = "FA2 is only supported on devices with compute capability >= 8" in text
    return facts
