"""Iteration-level simulator of a continuous-batching LLM server (vLLM V1-style scheduler).

The engine runs in iterations. Each iteration:
  1. every running request that has finished prefill decodes one token (1 budget token each);
  2. the remaining token budget (``max_num_batched_tokens``) goes to prompt chunks, oldest first
     (chunked prefill), admitting waiting requests while ``max_num_seqs`` allows.

Iteration time is a per-iteration roofline with four calibrated terms:
    t_iter = a                                   fixed per-step cost (launches, sampling, scheduler)
           + max(T * c1, t_w)                    the linear layers: T = prefill + decode tokens in the
                                                 batch; compute-bound (T * c1) for big batches,
                                                 weight-streaming-bound (t_w) for small ones
           + sum_chunks c2 * n * (s + n/2)       causal attention of a prefill chunk of n tokens
                                                 starting at context s
           + sum_decoding b1 * context           decode attention: reading each sequence's KV cache
The max() is the point: decode tokens that share an iteration with a prefill chunk ride along in
the same weight read, which is why mixed (chunked-prefill) batches are cheap.

Clients are closed-loop: N users each send a request, wait for the full answer, optionally think
for Z seconds, and send the next one. That matches the load generator's ``closed`` mode.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class EngineParams:
    prefill_per_token_s: float  # c1
    prefill_per_token_ctx_s: float  # c2, attention cost per (token x attended token)
    step_overhead_s: float  # a
    weight_stream_s: float  # t_w, time to stream the weights once (memory-bound floor of an iteration)
    decode_per_ctx_token_s: float  # b1
    client_overhead_s: float = 0.0  # HTTP + tokenisation + detokenisation, added to TTFT and latency
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    block_size: int = 16
    # Serving-path term: an empirical per-iteration cost frontend_per_seq_s * n + frontend_per_seq2_s * n^2
    # for n running streams; the iteration takes max(GPU time, this). 0 = GPU-only model. Fitted by
    # scripts/fit_frontend.py. Named for the first hypothesis (CPU front end); on the WSL laptop what it
    # mostly captures turned out to be GPU memory spilling to host RAM (JOURNAL, 23 Nov), so treat it as a
    # description of the measured serving curve, not a mechanism.
    frontend_per_seq_s: float = 0.0
    frontend_per_seq2_s: float = 0.0


@dataclass(frozen=True)
class Workload:
    prompt_tokens: int
    output_tokens: int  # mean output length
    output_tokens_sd: float = 0.0  # spread of output lengths (EOS stops); 0 = every answer identical
    shared_prefix_tokens: int = 0  # tokens identical across requests (reusable by the prefix cache)
    reuse_fraction: float = 1.0  # share of requests that carry the shared prefix
    think_time_s: float = 0.0  # mean user think time; drawn from an exponential distribution


@dataclass
class _Req:
    user: int
    arrival: float
    prefill_left: int
    context: int
    out_left: int
    out_total: int = 0
    cls: int = 0  # index of the workload class in a mix
    first_token: float | None = None


@dataclass
class SimResult:
    concurrency: int
    throughput_rps: float
    out_tokens_per_s: float
    ttft: np.ndarray
    latency: np.ndarray
    tpot: np.ndarray
    mean_batch: float
    mean_waiting: float
    prefill_time_share: float
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "concurrency": self.concurrency,
            "req_per_s": self.throughput_rps,
            "out_tokens_per_s": self.out_tokens_per_s,
            "ttft_p50": float(np.percentile(self.ttft, 50)),
            "ttft_p95": float(np.percentile(self.ttft, 95)),
            "lat_p50": float(np.percentile(self.latency, 50)),
            "lat_p95": float(np.percentile(self.latency, 95)),
            "tpot_mean_ms": 1e3 * float(np.mean(self.tpot)),
            "mean_batch": self.mean_batch,
            "mean_waiting": self.mean_waiting,
            "prefill_time_share": self.prefill_time_share,
        }


def simulate_closed_loop(
    p: EngineParams,
    w: Workload | list[tuple[float, Workload]],
    concurrency: int,
    prefix_caching: bool,
    n_requests: int = 400,
    warmup_requests: int | None = None,
    seed: int = 0,
    measure: str = "steady",
    cache_warm: bool = True,
    arrival_times: np.ndarray | None = None,
    window: tuple[float, float] | None = None,
    policy: str = "fcfs",
) -> SimResult:
    """Simulate N closed-loop users.

    measure="steady": discard ``warmup_requests`` completions, then report throughput over the
        window between the last discarded and the final completion (no ramp-up or drain).
    measure="legacy": replay the smoke-test harness exactly: ``n_requests`` in total shared by the
        N workers, throughput = n_requests / (time from first send to last completion), percentiles
        over every request. At high N this includes ramp-up and drain and under-reports capacity.
    cache_warm: the shared prefix is already in the prefix cache at t = 0 (the harness sends warm-up
        requests of the same workload first). With a cold cache, the first wave of N requests all
        prefill the full prompt, because in-flight requests cannot share blocks that are not yet computed.
    w: one Workload, or a mix [(weight, Workload), ...]; each request draws its class by weight, and
        each class keeps its own shared prefix in the cache.
    policy: "fcfs" (arrival order) or "sjf" (admit the waiting request with the shortest answer first; non-preemptive).
    arrival_times + measure="window": open loop (see simulate_open_loop). Request i arrives at
        arrival_times[i] whatever the engine does; ``window`` = (t0, t1) mirrors the harness: throughput
        counts completions inside it, latency percentiles use requests that arrived inside it.
    """
    if measure not in ("steady", "legacy", "window"):
        raise ValueError(measure)
    rng = np.random.default_rng(seed)
    mix = w if isinstance(w, list) else [(1.0, w)]
    classes = [c for _, c in mix]
    weights = np.array([x for x, _ in mix], dtype=float)
    weights /= weights.sum()
    if arrival_times is not None:
        concurrency, warmup = len(arrival_times), 0
        n_requests = len(arrival_times)
    elif measure == "legacy":
        warmup = 0
    else:
        warmup = concurrency if warmup_requests is None else warmup_requests
    issue_limit = n_requests if measure == "legacy" else float("inf")
    cached_ready = [cache_warm] * len(classes)  # otherwise set once a class's prefix has been computed
    t = 0.0
    waiting: list[_Req] = []
    running: list[_Req] = []
    done: list[tuple[float, float, float, int, float]] = []  # arrival, ttft, latency, out_tokens, end
    # time each user's next request reaches the engine (open loop: each "user" sends exactly once)
    next_send = [0.0] * concurrency if arrival_times is None else [float(x) for x in arrival_times]
    issued = 0
    busy_prefill = busy_total = 0.0
    batch_acc = wait_acc = steps = 0

    def new_request(user: int, now: float) -> _Req:
        nonlocal issued
        issued += 1
        k = int(rng.choice(len(classes), p=weights)) if len(classes) > 1 else 0
        wk = classes[k]
        uncached = wk.prompt_tokens
        reusable = rng.random() < wk.reuse_fraction
        if prefix_caching and reusable and cached_ready[k] and wk.shared_prefix_tokens:
            hit = (wk.shared_prefix_tokens // p.block_size) * p.block_size
            uncached = max(wk.prompt_tokens - hit, 1)
        osl = wk.output_tokens
        if wk.output_tokens_sd > 0:
            osl = int(np.clip(round(rng.normal(wk.output_tokens, wk.output_tokens_sd)), 2, 4 * wk.output_tokens))
        return _Req(user, now, uncached, wk.prompt_tokens - uncached, osl, osl, k)

    pending = list(range(concurrency))  # users whose request has not reached the engine yet
    while len(done) < n_requests + warmup:
        # Requests whose send time has passed join the waiting queue.
        still = []
        for u in pending:
            if next_send[u] <= t + 1e-12 and issued < issue_limit:
                waiting.append(new_request(u, next_send[u]))
            else:
                still.append(u)
        pending = still

        if not running and not waiting:
            if issued >= issue_limit:
                break
            t = min(next_send[u] for u in pending)  # idle until the next arrival
            continue

        budget = p.max_num_batched_tokens
        decoding = [r for r in running if r.prefill_left == 0]
        budget -= len(decoding)
        # Continue prefill for admitted requests first, then admit new ones (FCFS).
        chunks: list[tuple[_Req, int]] = []
        for r in running:
            if r.prefill_left > 0 and budget > 0:
                c = min(r.prefill_left, budget)
                chunks.append((r, c))
                budget -= c
        while waiting and budget > 0 and len(running) < p.max_num_seqs:
            if policy == "sjf":  # non-preemptive shortest-job-first by (known) answer length, as vLLM's priority policy
                r = waiting.pop(min(range(len(waiting)), key=lambda j: (waiting[j].out_total, waiting[j].arrival)))
            else:
                r = waiting.pop(0)
            running.append(r)
            c = min(r.prefill_left, budget)
            chunks.append((r, c))
            budget -= c
        n_tokens = len(decoding) + sum(c for _, c in chunks)
        t_linear = max(n_tokens * p.prefill_per_token_s, p.weight_stream_s)
        t_attn_pf = sum(p.prefill_per_token_ctx_s * c * (r.context + c / 2) for r, c in chunks)
        t_attn_dec = sum(p.decode_per_ctx_token_s * r.context for r in decoding)
        t_pf = t_attn_pf + (t_linear if chunks else 0.0)  # time attributable to prompt processing
        dt = p.step_overhead_s + t_linear + t_attn_pf + t_attn_dec
        n_run = len(running)
        dt = max(dt, p.frontend_per_seq_s * n_run + p.frontend_per_seq2_s * n_run * n_run)
        t += dt
        busy_prefill += t_pf
        busy_total += dt
        batch_acc += len(decoding)
        wait_acc += len(waiting)
        steps += 1

        finished: list[_Req] = []
        for r in decoding:
            r.context += 1
            r.out_left -= 1
            if r.out_left <= 0:
                finished.append(r)
        for r, c in chunks:
            r.prefill_left -= c
            r.context += c
            if r.prefill_left == 0:  # the prefill step samples the first output token
                r.first_token = t
                r.out_left -= 1
                if classes[r.cls].shared_prefix_tokens:
                    cached_ready[r.cls] = True
                if r.out_left <= 0:
                    finished.append(r)

        for r in finished:
            running.remove(r)
            ttft = r.first_token - r.arrival + p.client_overhead_s
            lat = t - r.arrival + p.client_overhead_s
            done.append((r.arrival, ttft, lat, r.out_total, t + p.client_overhead_s))
            if arrival_times is None:
                z = classes[r.cls].think_time_s
                next_send[r.user] = t + p.client_overhead_s + (rng.exponential(z) if z > 0 else 0.0)
                pending.append(r.user)

    arr = np.array(done)
    if measure == "window":
        t0, t1 = window
        steady = arr[(arr[:, 0] >= t0) & (arr[:, 0] < t1)]
        n_end = int(((arr[:, 4] >= t0) & (arr[:, 4] < t1)).sum())
        ttft, lat, out = steady[:, 1], steady[:, 2], steady[:, 3]
        tpot = (lat - ttft) / np.maximum(out - 1, 1)
        rps = n_end / (t1 - t0)
        return SimResult(concurrency, rps, rps * float(out.mean()), ttft, lat, tpot,
                         mean_batch=batch_acc / max(steps, 1), mean_waiting=wait_acc / max(steps, 1),
                         prefill_time_share=busy_prefill / busy_total if busy_total else 0.0)
    if measure == "legacy":
        span = arr[:, 4].max()  # every worker sends its first request at t = 0
        steady = arr
    else:
        ends = np.sort(arr[:, 4])
        steady = arr[warmup:]
        span = ends[-1] - ends[warmup - 1] if warmup > 0 else ends[-1]
    arr = steady
    ttft, lat = arr[:, 1], arr[:, 2]
    out = arr[:, 3]
    tpot = (lat - ttft) / np.maximum(out - 1, 1)
    rps = len(steady) / span if span > 0 else math.nan
    return SimResult(
        concurrency, rps, rps * float(out.mean()), ttft, lat, tpot,
        mean_batch=batch_acc / max(steps, 1), mean_waiting=wait_acc / max(steps, 1),
        prefill_time_share=busy_prefill / busy_total if busy_total else 0.0,
        extra={"out_tokens": out},
    )


def simulate_open_loop(
    p: EngineParams,
    w: Workload | list[tuple[float, Workload]],
    rate: float,
    prefix_caching: bool,
    arrival: str = "poisson",
    cv: float = 1.0,
    warmup_s: float = 15.0,
    measure_s: float = 60.0,
    seed: int = 0,
) -> SimResult:
    """Open loop, as capbench.loadgen --mode open sends it: requests arrive at ``rate`` per second for
    warmup_s + measure_s seconds, regardless of completions. Gaps are exponential (poisson), gamma with
    coefficient of variation ``cv`` (shape 1/cv^2, the loadgen's bursty mode) or constant. Past
    capacity the queue grows for the whole window, so latency depends on the window length, as in the
    measurement. ``concurrency`` in the result is the number of requests sent."""
    rng = np.random.default_rng(seed + 7919)
    horizon = warmup_s + measure_s
    times, t = [], 0.0
    while True:
        if arrival == "poisson":
            gap = rng.exponential(1.0 / rate)
        elif arrival == "gamma":
            k = 1.0 / cv ** 2
            gap = rng.gamma(k, 1.0 / (k * rate))
        elif arrival == "constant":
            gap = 1.0 / rate
        else:
            raise ValueError(arrival)
        t += gap
        if t >= horizon:
            break
        times.append(t)
    return simulate_closed_loop(p, w, len(times), prefix_caching, seed=seed, measure="window",
                                arrival_times=np.array(times), window=(warmup_s, horizon))

