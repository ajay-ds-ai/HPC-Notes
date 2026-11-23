"""End-to-end and unit tests. Run with:  python -m pytest -q tests"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from capbench import legacy, loadgen, slo, specs, stats  # noqa: E402
from capbench.simulator import EngineParams, Workload, simulate_closed_loop  # noqa: E402
from capbench.workloads import RequestFactory, TokenCounter, WorkloadSpec  # noqa: E402
from fake_server import make_app  # noqa: E402
from capbench.telemetry import level_cpu  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    port = _free_port()
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(make_app())

    def serve():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        loop.run_forever()

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{port}"
    loop.call_soon_threadsafe(loop.stop)


# --- first principles -----------------------------------------------------------------------
def test_kv_formula_matches_vllm_log():
    m = specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"]
    assert m.kv_bytes_per_token() == 28672
    pred = specs.kv_cache_tokens(8.56 * specs.GiB, m)
    assert abs(pred - 320736) / 320736 < 0.002  # vLLM: "GPU KV cache size: 320,736 tokens"


def test_param_count_close_to_published():
    assert abs(specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"].params_total / 1.54e9 - 1) < 0.01
    assert abs(specs.QWEN25["Qwen/Qwen2.5-7B-Instruct"].params_total / 7.62e9 - 1) < 0.01


def test_decode_is_memory_bound_on_t4():
    m, g = specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"], specs.GPUS["T4"]
    assert specs.decode_arithmetic_intensity(m, 32, 1500) < g.ridge_point


# --- workloads ------------------------------------------------------------------------------
def test_prompts_unique_across_levels_and_reuse_fraction():
    spec = WorkloadSpec("t", "doc", input_tokens=300, output_tokens=8, reuse=0.5)
    f = RequestFactory(spec, "runA", TokenCounter())
    a = [f.build("L0", i) for i in range(200)]
    b = [f.build("L1", i) for i in range(200)]
    assert all(x[0][0]["content"] != y[0][0]["content"] for x, y in zip(a, b))  # no cross-level reuse
    shared = np.mean([t["shared"] for _, t in a])
    assert 0.4 < shared < 0.6
    doc = f.shared_document()
    assert all(m[0]["content"].startswith(doc) for m, t in a if t["shared"])


def test_document_length_close_to_target():
    f = RequestFactory(WorkloadSpec("t", "doc", input_tokens=1500, reuse=0.0), "r", TokenCounter())
    msgs, _ = f.build("L0", 0)
    assert abs(TokenCounter().count(msgs[0]["content"]) - 1500) < 60


# --- SLO and statistics ---------------------------------------------------------------------
def test_capacity_interpolation():
    d = pd.DataFrame({"concurrency": [1, 2, 4, 8], "ttft_p95": [0.1, 0.2, 0.5, 1.5],
                      "tpot_mean_ms": [20, 22, 30, 60], "lat_p95": [1, 2, 4, 12]})
    users, how = slo.capacity(d, slo.STRICT)  # TTFT crosses 1 s at 6, TPOT crosses 50 ms at ~6.7
    assert how == "interpolated" and abs(users - 6.0) < 1e-9
    users, how = slo.capacity(d, slo.E2E_10S)
    assert abs(users - 7.0) < 1e-9


def test_bootstrap_ci_contains_median():
    x = np.random.default_rng(1).lognormal(size=500)
    v, lo, hi = stats.bootstrap_ci(x)
    assert lo < v < hi


# --- simulator ------------------------------------------------------------------------------
def test_simulator_saturates_at_prefill_bound():
    p = EngineParams(1.8e-4, 3.2e-7, 0.0, 0.018, 7e-7, 0.027)
    d = 1408 * 1.8e-4 + 3.2e-7 * 1408**2 / 2  # GPU seconds of prefill per request
    r = simulate_closed_loop(p, Workload(1408, 100, 0, 20), 64, prefix_caching=False, n_requests=300)
    assert r.throughput_rps < 1 / d  # can never beat the bottleneck
    assert r.throughput_rps > 0.8 / d  # and is close to it when saturated


def test_littles_law_in_simulator():
    p = EngineParams(1.8e-4, 3.2e-7, 0.0, 0.018, 7e-7, 0.0)
    r = simulate_closed_loop(p, Workload(500, 50, 10, 20), 16, prefix_caching=False, n_requests=400)
    assert abs(r.throughput_rps * r.latency.mean() / 16 - 1) < 0.1  # N = X * R (Z = 0)


# --- legacy data ----------------------------------------------------------------------------
def test_legacy_ingest_and_log_parse():
    df = legacy.load_legacy(include_invalid=True)
    assert len(df) == 40 and df.valid.sum() == 35
    log = legacy.parse_vllm_log(legacy.LEGACY_DIR / "vllm_cache_OFF.log")
    assert log.prompt_tps.max() > 2000 and (log.waiting > 0).any()
    facts = legacy.parse_server_facts(legacy.LEGACY_DIR / "vllm_cache_OFF.log")
    assert facts["attention_backend"] == "TRITON_ATTN" and facts["prefix_caching"] == "False"


# --- end to end against the fake server ------------------------------------------------------
@pytest.mark.parametrize("mode,levels", [("closed", "1,4"), ("open", "5,20")])
def test_loadgen_end_to_end(server_url, tmp_path, mode, levels):
    out = tmp_path / mode
    loadgen.main(["--base-url", server_url, "--model", "fake-model", "--workload", "doc1500-reuse50",
                  "--output-tokens", "8", "--mode", mode, "--levels", levels, "--warmup-s", "0.5",
                  "--measure-s", "2", "--settle-s", "0.1", "--stagger-s", "0.1", "--out", str(out),
                  "--server-pid", str(os.getpid())])  # the fake server runs in this process
    req = stats.load_requests(out)
    lv = pd.read_csv(out / "levels.csv")
    man = json.loads((out / "manifest.json").read_text())
    assert req.ok.all() and (req.output_tokens == 8).all()
    assert set(req.phase) >= {"warmup", "measure"}
    assert len(lv) == 2 and (lv.req_per_s > 0).all()
    assert man["fixed_output"] and man["workload"]["reuse"] == 0.5
    if mode == "closed":
        assert lv.req_per_s.iloc[1] > lv.req_per_s.iloc[0]  # 4 users beat 1 user
        # Little's law: in-flight ~= throughput x latency (loose: short window).
        assert abs(lv.littles_law_N.iloc[1] / lv.in_flight_mean.iloc[1] - 1) < 0.35
    assert (out / "vllm_metrics.csv").exists()
    cpu = level_cpu(out)  # CPU telemetry: one row per level, nothing negative, client never above the machine
    assert len(cpu) == 2 and (cpu.cpu_client_pct >= 0).all() and (cpu.cpu_server_pct >= 0).all()
    assert (cpu.cpu_client_pct <= cpu.cpu_cores * 100 + 1).all()


# --- data-parallel router --------------------------------------------------------------------
sys.path.insert(0, str(ROOT / "servers"))
from router import Router, add_label, make_app as make_router  # noqa: E402


def _serve(app, port):
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app)

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    return loop


def test_router_policies():
    r = Router(["a", "b", "c"], "jsq")
    r.inflight = [3, 1, 2]
    assert r.pick() == 1
    r.policy = "round_robin"
    assert [r.pick() for _ in range(4)] == [0, 1, 2, 0]
    r.policy = "p2c"
    r.inflight = [0, 9, 9]
    picks = [r.pick() for _ in range(200)]
    assert picks.count(0) > 100  # replica 0 wins whenever it is sampled
    assert add_label('vllm:x{model="m"} 3', "replica", "1") == 'vllm:x{model="m",replica="1"} 3'
    assert add_label("vllm:y 2.5", "replica", "0") == 'vllm:y{replica="0"} 2.5'


@pytest.mark.parametrize("policy", ["round_robin", "jsq"])
def test_router_end_to_end(tmp_path, policy):
    p1, p2, pr = _free_port(), _free_port(), _free_port()
    loops = [_serve(make_app(), p1), _serve(make_app(), p2)]
    time.sleep(0.5)
    loops.append(_serve(make_router(Router([f"http://127.0.0.1:{p1}", f"http://127.0.0.1:{p2}"], policy)), pr))
    time.sleep(0.5)
    out = tmp_path / policy
    loadgen.main(["--base-url", f"http://127.0.0.1:{pr}", "--model", "fake-model", "--workload", "chat",
                  "--output-tokens", "8", "--levels", "4", "--warmup-s", "0.3", "--measure-s", "1.5",
                  "--settle-s", "0.1", "--stagger-s", "0.1", "--reset-cache-between-levels", "--out", str(out)])
    req = stats.load_requests(out)
    assert req.ok.all() and (req.output_tokens == 8).all()
    m = pd.read_csv(out / "vllm_metrics.csv")
    assert set(m.labels.str.extract(r'replica="(\d)"')[0].dropna()) == {"0", "1"}
    man = json.loads((out / "manifest.json").read_text())
    assert man["cache_resets"] == ["HTTP 200"]
    for lp in loops:
        lp.call_soon_threadsafe(lp.stop)


# --- scaling (D1) and energy (D2) ------------------------------------------------------------
from capbench import energy, scaling  # noqa: E402


def test_amdahl_round_trip():
    for f in (0.0, 0.1, 0.4):
        assert abs(scaling.amdahl_serial_fraction(scaling.amdahl_speedup(f, 2), 2) - f) < 1e-12


def _fake_e11(root: Path):
    """Single GPU saturates at 1.5 req/s; DP doubles it; TP gives 1.8x and faster single requests."""
    def x1(n):
        return min(n, 8) * 0.19
    specs_ = {"single-doc": (x1, 2.0, 0.60), "dp2-jsq-doc": (lambda n: 2 * x1(n / 2), 2.0, 0.60),
              "tp2-doc": (lambda n: 1.8 * x1(n), 1.2, 0.33)}
    for cfg, (fx, lat1, ttft1) in specs_.items():
        for rep in range(3):
            d = root / "E11_two_gpus" / cfg / f"rep{rep}"
            d.mkdir(parents=True)
            levels = [1, 4, 8, 16, 32]
            rows = [{"level": f"L{i}", "level_value": n, "mode": "closed", "req_per_s": fx(n) * (1 + 0.01 * rep),
                     "out_tokens_per_s": 128 * fx(n), "lat_p50": max(lat1, n / max(fx(n), 1e-9)),
                     "lat_p95": 1.2 * max(lat1, n / max(fx(n), 1e-9)), "ttft_p50": ttft1, "ttft_p95": ttft1,
                     "tpot_mean_ms": 20 if cfg != "tp2-doc" else 12, "prompt_tokens_mean": 1540}
                    for i, n in enumerate(levels)]
            pd.DataFrame(rows).to_csv(d / "levels.csv", index=False)
            (d / "manifest.json").write_text(json.dumps({"mode": "closed", "levels_meta": [
                {"level": f"L{i}", "level_value": n, "level_start": 0, "warmup_s": 0, "measure_s": 45}
                for i, n in enumerate(levels)]}))


def test_scaling_analysis_on_synthetic_e11(tmp_path):
    _fake_e11(tmp_path)
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_runs import METRICS, load_all
    df = load_all(tmp_path)
    summ = stats.across_repeats(df, ["config", "level_value"], [m for m in METRICS if m in df.columns])
    s = scaling.strong_scaling(summ, "single-doc", "dp2-jsq-doc")
    assert abs(s.set_index("level").loc[32, "efficiency"] - 1.0) < 0.02  # both saturated: DP doubles throughput
    w = scaling.weak_scaling(summ, "single-doc", "dp2-jsq-doc")
    assert abs(w.set_index("users_per_gpu").loc[16, "weak_efficiency"] - 1.0) < 0.02
    lat = scaling.latency_speedup(summ, "single-doc", "tp2-doc")
    assert abs(lat["prefill_speedup"] - 0.60 / 0.33) < 0.01
    assert 0 < lat["prefill_serial_fraction"] < 0.2  # 1.82x on 2 GPUs -> Amdahl f ~ 0.10


def test_tp_model_sanity():
    m, link = specs.QWEN25["Qwen/Qwen2.5-1.5B-Instruct"], specs.LINKS["pcie3_p2p"]
    assert specs.tp_allreduce_bytes_per_token(m) == 2 * 28 * 1536 * 2
    s_pf = specs.tp_predicted_speedup(m, link, 0.56, 1408)
    s_dec = specs.tp_predicted_speedup(m, link, 0.015, 1)
    assert 1.5 < s_pf < 2.0 and s_dec < s_pf  # small decode steps pay relatively more all-reduce latency


def test_energy_from_gpu_log(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    t0 = 1000.0
    lines = ["unix_time,timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem,"
             "temperature.gpu,clocks_throttle_reasons.active"]
    for k in range(0, 201):  # 0.5 s samples over 100 s; GPU 0 busy at 70 W, GPU 1 idle at 14 W
        t = t0 + 0.5 * k
        lines.append(f"{t},x,0,100,50,12000,70.0,1350,5000,60,0x0000000000000004")
        lines.append(f"{t},x,1,0,0,0,14.0,300,405,45,0x0000000000000001")
    (d / "gpu.csv").write_text("\n".join(lines) + "\n")
    (d / "manifest.json").write_text(json.dumps({"levels_meta": [
        {"level": "L0", "level_value": 4, "level_start": t0, "warmup_s": 10, "measure_s": 50}]}))
    pd.DataFrame([{"level": "L0", "level_value": 4, "req_per_s": 2.0, "out_tokens_per_s": 256.0}]).to_csv(d / "levels.csv", index=False)
    e = energy.level_energy(d).iloc[0]
    assert e.active_gpus == 1 and abs(e.power_w - 70) < 0.5          # idle GPU excluded
    assert abs(e.energy_j - 3500) < 40                                # 70 W x 50 s
    assert abs(e.j_per_request - 35) < 0.5 and abs(e.output_tokens_per_j - 256 * 50 / 3500) < 0.05
    assert e.power_capped_share == 1.0 and abs(e.sm_clock_mhz - 1350) < 1


# --- AIPerf adapter --------------------------------------------------------------------------
from capbench import aiperf_adapter  # noqa: E402


def test_aiperf_record_conversion(tmp_path):
    ok = {"metadata": {"request_start_ns": 1_000_000_000_000, "request_end_ns": 1_000_600_000_000,
                       "benchmark_phase": "profiling", "was_cancelled": False, "x_request_id": "a"},
          "metrics": {"input_sequence_length": {"value": 550, "unit": "tokens"},
                      "time_to_first_token": {"value": 250.0, "unit": "ms"},
                      "request_latency": {"value": 600.0, "unit": "ms"},
                      "inter_chunk_latency": {"value": [5.0, 6.0], "unit": "ms"},
                      "output_sequence_length": {"value": 3, "unit": "tokens"}}, "error": None}
    bad = {"metadata": {"request_start_ns": 1_000_100_000_000, "request_end_ns": 1_000_100_500_000,
                        "was_cancelled": False}, "metrics": {},
           "error": {"code": 500, "type": "ServerError", "message": "boom"}}
    f = tmp_path / "profile_export.jsonl"
    f.write_text(json.dumps(ok) + "\n" + json.dumps(bad) + "\n")
    rows = aiperf_adapter.convert_level(aiperf_adapter.find_export(tmp_path), "L0", 4)
    r0, r1 = rows
    assert r0["ok"] and abs(r0["ttft"] - 0.25) < 1e-9 and abs(r0["latency"] - 0.6) < 1e-9
    assert r0["itl"] == [0.005, 0.006] and r0["output_tokens"] == 3 and r0["prompt_tokens"] == 550
    assert abs(r0["t_end"] - (1000.6)) < 1e-6 and abs(r0["t_first"] - 1000.25) < 1e-6
    assert not r1["ok"] and "ServerError" in r1["err"]
    meta = aiperf_adapter.level_meta(rows, "L0", 4, "closed", 45)
    assert meta["level_start"] == 1000.0 and meta["warmup_s"] == 0.0


def test_workload_mix_shares_and_end_to_end(server_url, tmp_path):
    from capbench.workloads import MixFactory, parse_mix
    f = MixFactory(parse_mix("chat:0.8,doc1500-unique:0.2"), "runM", TokenCounter())
    classes = [f.build("L0", i)[1]["class"] for i in range(1000)]
    share = classes.count("doc1500-unique") / len(classes)
    assert 0.16 < share < 0.24
    out = tmp_path / "mix"
    loadgen.main(["--base-url", server_url, "--model", "fake-model", "--mix", "chat:0.5,doc1500-unique:0.5",
                  "--output-tokens", "8", "--levels", "4", "--warmup-s", "0.3", "--measure-s", "1.5",
                  "--settle-s", "0.1", "--stagger-s", "0.1", "--out", str(out)])
    req = stats.load_requests(out)
    assert set(req["class"]) == {"chat", "doc1500-unique"} and req.ok.all()
    assert req.groupby("class").prompt_tokens.median()["doc1500-unique"] > 10 * req.groupby("class").prompt_tokens.median()["chat"]


# --- G1: Universal Scalability Law and Karp-Flatt ------------------------------------------------
def test_usl_recovers_parameters_and_peak():
    from capbench.usl import fit_usl, karp_flatt, usl
    n = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    x = usl(n, 2.0, 0.05, 0.002)
    f = fit_usl(n, x, lam=2.0)
    assert abs(f.sigma - 0.05) < 1e-4 and abs(f.kappa - 0.002) < 1e-6 and f.mape < 0.01
    assert abs(f.n_star - np.sqrt(0.95 / 0.002)) < 0.1  # retrograde past N* ~ 21.8
    g = fit_usl(n, x)  # lambda fitted too
    assert abs(g.lam - 2.0) < 1e-3
    # Pure Amdahl (kappa = 0): Karp-Flatt is flat at the serial fraction.
    e = karp_flatt(n, usl(n, 1.0, 0.1, 0.0), 1.0)
    assert np.isnan(e[0]) and np.allclose(e[1:], 0.1)


# --- L1: sparse fused penalties == vLLM's dense definition (CPU torch path) ---------------------------
def _dense_penalties(logits, prompt, output, pres, freq, rep):
    """vLLM 0.19 semantics (model_executor/layers/utils.py), written densely for reference."""
    import torch
    n, v = logits.shape
    def bins(t):
        b = torch.zeros(n, v + 1, dtype=torch.long)
        b.scatter_add_(1, t, torch.ones_like(t))
        return b[:, :v]
    pmask, ocount = bins(prompt) > 0, bins(output)
    omask = ocount > 0
    pen = torch.where(pmask | omask, rep[:, None].expand(n, v), torch.ones(n, v))
    logits = logits * torch.where(logits > 0, 1.0 / pen, pen)
    return logits - freq[:, None] * ocount - pres[:, None] * omask


def test_sparse_penalty_matches_dense_reference():
    torch = pytest.importorskip("torch")
    from kernels.sparse_penalty import apply_penalties_sparse
    g = torch.Generator().manual_seed(0)
    n, v = 6, 50
    logits = torch.randn(n, v, generator=g) * 3
    prompt = torch.randint(0, 20, (n, 7), generator=g)
    output = torch.randint(0, 20, (n, 9), generator=g)
    output[0, 4:] = v          # padded row
    prompt[1, :] = v           # row with an empty prompt
    output[2, :] = v           # row with no output yet
    pres, freq, rep = torch.full((n,), 0.3), torch.full((n,), 0.2), torch.full((n,), 1.1)
    want = _dense_penalties(logits.clone(), prompt, output, pres, freq, rep)
    got = apply_penalties_sparse(logits.clone(), prompt, output, pres, freq, rep)
    assert torch.allclose(got, want, atol=1e-5)
