#!/usr/bin/env python3
"""Baseline inference server: Hugging Face Transformers + a hand-written decode loop.

Exposes the same OpenAI-compatible streaming API as vLLM so the load generator, metrics and
analysis are identical across the baseline ladder:

  --batching serial   one request at a time (FIFO). The "weak baseline": no batching at all.
  --batching static   collect up to --max-batch requests (waiting at most --batch-window-ms),
                      left-pad them, prefill together, decode together until the LAST one ends.
                      Requests that arrive meanwhile wait for the next batch. This is the
                      pre-continuous-batching design that Orca (OSDI'22) and vLLM (SOSP'23) improve on.

  --batching continuous
                      our own iteration-level scheduler (servers/continuous_batcher.py): requests join
                      and leave the running batch at every decode step; prompts are prefilled whole,
                      first come first served, up to --prefill-budget prompt tokens per step.

  --cuda-graphs       our own optimisation on top of any mode: decode steps replay a captured
                      CUDA graph over a pre-allocated KV cache (servers/graph_decoder.py), removing
                      the CPU kernel-launch overhead that dominates eager decode on small models.

What it deliberately lacks, so the ablation isolates those features: no paged KV cache (each
batch allocates contiguous KV for its longest sequence), no continuous batching, no prefix cache,
no chunked prefill, and (without --cuda-graphs) no CUDA graphs; attention is PyTorch SDPA.

  python servers/hf_baseline_server.py --model Qwen/Qwen2.5-1.5B-Instruct --batching serial --port 8000
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import threading
import time
import uuid
from dataclasses import dataclass, field

import torch
from aiohttp import web
from transformers import AutoModelForCausalLM, AutoTokenizer

from continuous_batcher import ContinuousBatcher
from graph_decoder import GraphDecoder


@dataclass
class Job:
    prompt_ids: list[int]
    max_tokens: int
    ignore_eos: bool
    queue: asyncio.Queue
    loop: asyncio.AbstractEventLoop
    t_arrive: float = field(default_factory=time.time)

    def emit(self, item):
        self.loop.call_soon_threadsafe(self.queue.put_nowait, item)


class Engine:
    def __init__(self, model_id: str, dtype: str, batching: str, max_batch: int, window_ms: float, attn: str,
                 cuda_graphs: bool = False, max_len: int = 2048, cache_lengths=(512, 1024, 2048),
                 prefill_budget: int = 4096, cb_buckets=None):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), attn_implementation=attn).cuda().eval()
        # Transformers renamed past_key_values -> cache (5.2x); support both so Kaggle's version works.
        self.cache_kw = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        self.model_id = model_id
        self.batching = batching
        self.max_batch = 1 if batching == "serial" else max_batch
        self.window_s = window_ms / 1000
        self.graphs = None
        self.cb = None
        self.prefill_budget = prefill_budget
        if batching == "continuous":
            self.cb = ContinuousBatcher(self.model, slots=max_batch, max_len=max_len, capture=cuda_graphs,
                                        buckets=cb_buckets)
        elif cuda_graphs:
            buckets = tuple(b for b in (1, 2, 4, 8, 16, 32) if b < self.max_batch) + (self.max_batch,)
            self.graphs = GraphDecoder(self.model, max_len, buckets=buckets, lengths=cache_lengths)
        self.pending: list[Job] = []
        self.cv = threading.Condition()
        self.stats = {"prompt_tokens_total": 0, "generation_tokens_total": 0, "batches_total": 0,
                      "running": 0, "waiting": 0, "batch_size_sum": 0}
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, job: Job):
        with self.cv:
            self.pending.append(job)
            self.stats["waiting"] = len(self.pending)
            self.cv.notify()

    def _take_batch(self) -> list[Job]:
        with self.cv:
            while not self.pending:
                self.cv.wait()
            if self.max_batch > 1:  # give stragglers a short window to join the batch
                deadline = time.time() + self.window_s
                while len(self.pending) < self.max_batch and time.time() < deadline:
                    self.cv.wait(timeout=max(0.0, deadline - time.time()))
            batch, self.pending = self.pending[: self.max_batch], self.pending[self.max_batch:]
            self.stats["waiting"] = len(self.pending)
            return batch

    def _finish(self, seq, j: Job):
        j.emit({"done": True, "prompt_tokens": len(j.prompt_ids), "completion_tokens": seq.produced})
        self.cb.retire(seq)

    def _continuous_worker(self):
        cb, eos = self.cb, self.tok.eos_token_id
        while True:
            with self.cv:
                while not self.pending and not cb.active:
                    self.cv.wait()
                admitted, budget = [], self.prefill_budget
                while self.pending and cb.free_slots() > len(admitted):
                    n = len(self.pending[0].prompt_ids)
                    if admitted and n > budget:
                        break  # prompt budget for this iteration spent; decode first, admit later
                    if not admitted and not cb.make_room(n):
                        break
                    if n > cb.c and cb.active:
                        break
                    admitted.append(self.pending.pop(0))
                    budget -= n
                self.stats["waiting"] = len(self.pending)
            for j in admitted:
                try:
                    seq, first = cb.admit(j, j.prompt_ids)
                except Exception as e:
                    j.emit({"error": f"{type(e).__name__}: {str(e)[:200]}"})
                    continue
                self.stats["prompt_tokens_total"] += len(j.prompt_ids)
                self.stats["generation_tokens_total"] += 1
                j.emit({"token": self.tok.decode([first], skip_special_tokens=True)})
                if j.max_tokens <= 1 or (not j.ignore_eos and first == eos):
                    self._finish(seq, j)
            self.stats["running"] = len(cb.active)
            if not cb.active:
                continue
            for seq in list(cb.active):  # never let a window outgrow the static cache
                if cb.window(seq) + 1 >= cb.L:
                    self._finish(seq, seq.job)
            try:
                out = cb.step()
            except Exception as e:  # report to every active request, then start clean
                for seq in list(cb.active):
                    seq.job.emit({"error": f"{type(e).__name__}: {str(e)[:200]}"})
                    cb.retire(seq)
                continue
            self.stats["batches_total"] += 1
            self.stats["batch_size_sum"] += len(out)
            for seq, t in out:
                j = seq.job
                self.stats["generation_tokens_total"] += 1
                j.emit({"token": self.tok.decode([t], skip_special_tokens=True)})
                if seq.produced >= j.max_tokens or (not j.ignore_eos and t == eos):
                    self._finish(seq, j)

    def _worker(self):
        if self.cb is not None:
            self._continuous_worker()
            return
        while True:
            batch = self._take_batch()
            self.stats["running"] = len(batch)
            try:
                self._generate(batch)
            except Exception as e:  # OOM on a big batch is a result: report it to every client
                for j in batch:
                    j.emit({"error": f"{type(e).__name__}: {str(e)[:200]}"})
                torch.cuda.empty_cache()
            self.stats["running"] = 0

    @torch.inference_mode()
    def _generate(self, batch: list[Job]):
        dev = self.model.device
        width = max(len(j.prompt_ids) for j in batch)
        ids = torch.full((len(batch), width), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, j in enumerate(batch):  # left padding so every sequence ends at the same column
            ids[r, width - len(j.prompt_ids):] = torch.tensor(j.prompt_ids)
            mask[r, width - len(j.prompt_ids):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)

        if self.graphs is not None:
            # Smallest static cache that holds the prompt plus the longest requested answer.
            needed = width + max(j.max_tokens for j in batch)
            bucket, logits = self.graphs.prefill(ids, mask, needed_len=needed)
            nxt = logits.argmax(-1)
        else:
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
            past = getattr(out, self.cache_kw)
            nxt = out.logits[:, -1, :].argmax(-1)
        self.stats["prompt_tokens_total"] += int(mask.sum())
        self.stats["batches_total"] += 1
        self.stats["batch_size_sum"] += len(batch)

        produced = [0] * len(batch)
        done = [False] * len(batch)
        steps = max(j.max_tokens for j in batch)
        if self.graphs is not None:
            steps = min(steps, self.graphs.slots[bucket]["length"] - width)  # the static cache has a fixed length
        eos = self.tok.eos_token_id
        for step in range(steps):
            toks = nxt.tolist()
            for r, j in enumerate(batch):
                if done[r]:
                    continue
                produced[r] += 1
                self.stats["generation_tokens_total"] += 1
                j.emit({"token": self.tok.decode([toks[r]], skip_special_tokens=True)})
                if produced[r] >= j.max_tokens or step == steps - 1 or (not j.ignore_eos and toks[r] == eos):
                    done[r] = True
                    j.emit({"done": True, "prompt_tokens": len(j.prompt_ids), "completion_tokens": produced[r]})
            if all(done):
                break
            # Finished rows keep decoding (static batching cannot drop them); that waste is the point.
            if self.graphs is not None:
                nxt = self.graphs.decode(bucket, nxt).argmax(-1)
                continue
            mask = torch.cat([mask, torch.ones((len(batch), 1), dtype=mask.dtype, device=dev)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = self.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos,
                             use_cache=True, **{self.cache_kw: past})
            past = getattr(out, self.cache_kw)
            nxt = out.logits[:, -1, :].argmax(-1)


def make_app(engine: Engine) -> web.Application:
    async def models(_):
        return web.json_response({"object": "list", "data": [{"id": engine.model_id, "object": "model"}]})

    async def version(_):
        graphs = engine.graphs is not None or (engine.cb is not None and engine.cb.graph is not None)
        return web.json_response({"version": f"hf-baseline-{engine.batching}{'-graphs' if graphs else ''}",
                                  "torch": torch.__version__})

    async def tokenize(request):
        body = await request.json()
        return web.json_response({"count": len(engine.tok(body["prompt"])["input_ids"])})

    async def metrics(_):
        s = engine.stats
        lines = [f'vllm:num_requests_running{{engine="hf"}} {s["running"]}',
                 f'vllm:num_requests_waiting{{engine="hf"}} {s["waiting"]}',
                 f'vllm:prompt_tokens_total{{engine="hf"}} {s["prompt_tokens_total"]}',
                 f'vllm:generation_tokens_total{{engine="hf"}} {s["generation_tokens_total"]}',
                 f'hf:batches_total {s["batches_total"]}', f'hf:batch_size_sum {s["batch_size_sum"]}',
                 f'hf:gpu_memory_allocated_bytes {torch.cuda.memory_allocated()}',
                 f'hf:gpu_memory_max_allocated_bytes {torch.cuda.max_memory_allocated()}']
        return web.Response(text="\n".join(lines) + "\n")

    async def chat(request):
        body = await request.json()
        text = engine.tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
        ids = engine.tok(text)["input_ids"]
        max_tokens = int(body.get("max_tokens") or 128)
        ignore_eos = bool(body.get("ignore_eos")) or int(body.get("min_tokens") or 0) >= max_tokens
        q: asyncio.Queue = asyncio.Queue()
        engine.submit(Job(ids, max_tokens, ignore_eos, q, asyncio.get_running_loop()))
        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        while True:
            item = await q.get()
            if "error" in item:
                await resp.write(f"data: {json.dumps({'error': item['error']})}\n\n".encode())
                break
            if "token" in item:
                chunk = {"id": rid, "object": "chat.completion.chunk", "model": engine.model_id,
                         "choices": [{"index": 0, "delta": {"content": item["token"] or " "}}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            if item.get("done"):
                usage = {"id": rid, "choices": [], "usage": {"prompt_tokens": item["prompt_tokens"],
                                                              "completion_tokens": item["completion_tokens"]}}
                await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
                break
        await resp.write(b"data: [DONE]\n\n")
        return resp

    app = web.Application(client_max_size=16 * 1024**2)
    app.add_routes([web.get("/v1/models", models), web.get("/version", version), web.post("/tokenize", tokenize),
                    web.get("/metrics", metrics), web.post("/v1/chat/completions", chat)])
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batching", choices=["serial", "static", "continuous"], default="serial")
    ap.add_argument("--prefill-budget", type=int, default=4096, help="continuous: prompt tokens admitted per iteration")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--batch-window-ms", type=float, default=50)
    ap.add_argument("--attn", default="sdpa", help="eager | sdpa | flash_attention_2")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay captured CUDA graphs for decode steps")
    ap.add_argument("--max-model-len", type=int, default=2048, help="longest static KV cache with --cuda-graphs")
    ap.add_argument("--cache-lengths", default="512,1024,2048",
                    help="static cache length buckets with --cuda-graphs; every (batch, length) pair is pre-allocated, "
                         "so on small GPUs keep the list short (a 4 GB laptop: 512,1024 with --max-model-len 1024)")
    ap.add_argument("--cb-buckets", default="",
                    help="continuous: batch buckets, e.g. 1,2,4,8,16 (one CUDA graph each; default: all slots every step)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    engine = Engine(a.model, a.dtype, a.batching, a.max_batch, a.batch_window_ms, a.attn,
                    a.cuda_graphs, a.max_model_len, tuple(int(x) for x in a.cache_lengths.split(",")),
                    a.prefill_budget, tuple(int(x) for x in a.cb_buckets.split(",")) if a.cb_buckets else None)
    web.run_app(make_app(engine), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
