"""A fake OpenAI-compatible streaming server for testing the harness without a GPU.

It models a single-GPU engine crudely: prefill takes prompt_tokens / prefill_tps, and each decode
step takes step_s * (1 + running / batch_scale). Enough to make concurrency matter in tests.
"""
from __future__ import annotations

import asyncio
import json

from aiohttp import web


class FakeEngine:
    def __init__(self, prefill_tps=20000.0, step_s=0.002, batch_scale=8.0):
        self.prefill_tps = prefill_tps
        self.step_s = step_s
        self.batch_scale = batch_scale
        self.running = 0
        self.prompt_total = 0
        self.gen_total = 0

    @staticmethod
    def count(text: str) -> int:
        return max(1, int(len(text.split()) * 1.9))


def make_app(engine: FakeEngine | None = None) -> web.Application:
    eng = engine or FakeEngine()

    async def models(_):
        return web.json_response({"object": "list", "data": [{"id": "fake-model"}]})

    async def version(_):
        return web.json_response({"version": "fake-0.1"})

    async def tokenize(request):
        body = await request.json()
        return web.json_response({"count": eng.count(body["prompt"])})

    async def metrics(_):
        lines = [
            f'vllm:num_requests_running{{model_name="fake-model"}} {eng.running}',
            'vllm:num_requests_waiting{model_name="fake-model"} 0',
            f'vllm:prompt_tokens_total{{model_name="fake-model"}} {eng.prompt_total}',
            f'vllm:generation_tokens_total{{model_name="fake-model"}} {eng.gen_total}',
        ]
        return web.Response(text="\n".join(lines) + "\n")

    async def chat(request):
        body = await request.json()
        prompt = " ".join(m["content"] for m in body["messages"])
        p_tokens = eng.count(prompt)
        n_out = int(body.get("max_tokens", 16))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        eng.running += 1
        try:
            await asyncio.sleep(p_tokens / eng.prefill_tps)
            eng.prompt_total += p_tokens
            for k in range(n_out):
                if k:
                    await asyncio.sleep(eng.step_s * (1 + eng.running / eng.batch_scale))
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{k} "}}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                eng.gen_total += 1
            usage = {"choices": [], "usage": {"prompt_tokens": p_tokens, "completion_tokens": n_out}}
            await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
        finally:
            eng.running -= 1
        return resp

    async def reset(_):
        return web.Response(status=200)

    app = web.Application()
    app.add_routes([web.get("/v1/models", models), web.get("/version", version), web.post("/tokenize", tokenize),
                    web.get("/metrics", metrics), web.post("/v1/chat/completions", chat),
                    web.post("/reset_prefix_cache", reset)])
    return app


if __name__ == "__main__":
    web.run_app(make_app(), port=8011)
