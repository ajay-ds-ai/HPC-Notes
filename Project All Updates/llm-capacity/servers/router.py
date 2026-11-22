#!/usr/bin/env python3
"""Data-parallel request router: one OpenAI-compatible endpoint in front of N inference replicas.

Scale-out (one full model copy per GPU, requests spread across them) is the alternative to
scale-up (tensor parallelism: one model split across GPUs, an all-reduce per layer). On 2xT4 over
PCIe, the router is how we measure scale-out.

Policies (queueing theory predicts their tail behaviour):
  round_robin  requests in turn; ignores load. With variable request sizes a long request can
               leave one replica backed up while the other idles.
  jsq          join-the-shortest-queue: send to the replica with the fewest requests in flight.
               Near-optimal for homogeneous servers (Winston 1977; Whitt 1986).
  p2c          power of two choices: sample two replicas, pick the less loaded. Most of JSQ's
               benefit with O(1) state, which matters at scale (Mitzenmacher 2001).

Streaming responses are relayed chunk by chunk, so TTFT and inter-token gaps measured by the load
generator are those of the replica plus a small proxy cost. /metrics concatenates every
replica's Prometheus metrics with an extra replica="i" label, plus the router's own counters.

    python servers/router.py --backends http://127.0.0.1:8001 http://127.0.0.1:8002 --policy jsq --port 8000
"""
from __future__ import annotations

import argparse
import itertools
import random
import re

import aiohttp
from aiohttp import web

HOP_HEADERS = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}


class Router:
    def __init__(self, backends: list[str], policy: str, seed: int = 0):
        self.backends = [b.rstrip("/") for b in backends]
        self.policy = policy
        self.inflight = [0] * len(self.backends)
        self.sent = [0] * len(self.backends)
        self.rr = itertools.cycle(range(len(self.backends)))
        self.rng = random.Random(seed)
        self.session: aiohttp.ClientSession | None = None

    def pick(self) -> int:
        if self.policy == "round_robin":
            return next(self.rr)
        if self.policy == "jsq":
            low = min(self.inflight)
            ties = [i for i, n in enumerate(self.inflight) if n == low]
            return ties[self.rng.randrange(len(ties))]
        if self.policy == "p2c":
            a, b = self.rng.sample(range(len(self.backends)), 2) if len(self.backends) > 1 else (0, 0)
            return a if self.inflight[a] <= self.inflight[b] else b
        raise ValueError(self.policy)

    async def start(self, _app):
        # No connection cap: a capped pool would silently queue requests inside the router.
        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                             timeout=aiohttp.ClientTimeout(total=None))

    async def stop(self, _app):
        await self.session.close()

    async def relay(self, request: web.Request, i: int) -> web.StreamResponse:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS | {"host"}}
        async with self.session.request(request.method, self.backends[i] + request.rel_url.path_qs,
                                        data=body, headers=headers) as up:
            resp = web.StreamResponse(status=up.status,
                                      headers={k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS})
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

    async def completions(self, request: web.Request):
        i = self.pick()
        self.inflight[i] += 1
        self.sent[i] += 1
        try:
            return await self.relay(request, i)
        finally:
            self.inflight[i] -= 1

    async def first_backend(self, request: web.Request):
        return await self.relay(request, 0)

    async def broadcast(self, request: web.Request):
        statuses = []
        for i in range(len(self.backends)):
            async with self.session.post(self.backends[i] + request.rel_url.path) as r:
                statuses.append(r.status)
        return web.json_response({"replica_status": statuses}, status=200 if all(s == 200 for s in statuses) else 502)

    async def metrics(self, _request: web.Request):
        lines = [f'router_inflight{{replica="{i}"}} {n}' for i, n in enumerate(self.inflight)]
        lines += [f'router_requests_total{{replica="{i}"}} {n}' for i, n in enumerate(self.sent)]
        for i, b in enumerate(self.backends):
            try:
                async with self.session.get(b + "/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    text = await r.text()
            except Exception:
                continue
            for line in text.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                lines.append(add_label(line, "replica", str(i)))
        return web.Response(text="\n".join(lines) + "\n")


def add_label(line: str, key: str, value: str) -> str:
    """'name{a="b"} 1' -> 'name{a="b",key="value"} 1'; 'name 1' -> 'name{key="value"} 1'."""
    m = re.match(r"^([^\s{]+)(\{[^}]*\})?\s+(.*)$", line)
    if not m:
        return line
    name, labels, rest = m.groups()
    if labels and labels != "{}":
        labels = labels[:-1] + f',{key}="{value}"}}'
    else:
        labels = f'{{{key}="{value}"}}'
    return f"{name}{labels} {rest}"


def make_app(router: Router) -> web.Application:
    app = web.Application(client_max_size=64 * 1024**2)
    app.on_startup.append(router.start)
    app.on_cleanup.append(router.stop)
    app.add_routes([
        web.post("/v1/chat/completions", router.completions),
        web.post("/v1/completions", router.completions),
        web.get("/v1/models", router.first_backend),
        web.get("/version", router.first_backend),
        web.post("/tokenize", router.first_backend),
        web.post("/reset_prefix_cache", router.broadcast),
        web.post("/start_profile", router.broadcast),
        web.post("/stop_profile", router.broadcast),
        web.get("/metrics", router.metrics),
    ])
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", nargs="+", required=True)
    ap.add_argument("--policy", choices=["round_robin", "jsq", "p2c"], default="jsq")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    web.run_app(make_app(Router(a.backends, a.policy, a.seed)), host=a.host, port=a.port, access_log=None)


if __name__ == "__main__":
    main()
