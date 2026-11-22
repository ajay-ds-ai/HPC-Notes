"""CUDA-graph decode for Hugging Face causal LMs: one launch per decode step instead of hundreds.

Why: in eager PyTorch every decode step launches each kernel from Python (Qwen2.5-0.5B: ~24 layers x
~15 kernels). On a laptop, those launches took ~25 ms of a 33 ms step while the GPU was busy for 8 ms.
A CUDA graph records the step once and replays it with a single launch.

Graphs replay fixed memory addresses and shapes, so:
  * the KV cache is a StaticCache pre-allocated to (batch bucket, max_len);
  * inputs (token ids, positions, write position, attention mask) live in static buffers that are
    updated in place before each replay;
  * one graph is captured per (batch bucket, length bucket); a batch is padded up to its batch
    bucket and placed in the shortest cache that holds prompt + answer.
Left padding makes every row of a static batch write its next token at the same cache column, so a
single scalar write position (cache_position) serves the whole batch.

Why length buckets: attention over a StaticCache reads the whole pre-allocated length every step,
masked or not. With one 2,048-token cache, a batch of 16 short chats (~300 tokens) read ~6x more KV
than needed, and graphs became slower than eager at batch 16 (laptop: 48 vs 37 ms per step).
Graphs remove launch overhead (dominant at small batch); right-sized caches remove the over-read
(dominant at large batch).
"""
from __future__ import annotations

import inspect

import torch
from transformers import StaticCache


def make_static_cache(model, batch: int, max_len: int) -> StaticCache:
    """StaticCache's constructor changed across Transformers versions (4.x needs batch size, device and
    dtype up front; 5.x allocates lazily); pass whichever arguments this version accepts."""
    params = inspect.signature(StaticCache.__init__).parameters
    kw = {"config": model.config, "max_cache_len": max_len}
    optional = {"max_batch_size": batch, "batch_size": batch, "device": model.device, "dtype": model.dtype}
    kw.update({k: v for k, v in optional.items() if k in params})
    return StaticCache(**kw)


class GraphDecoder:
    def __init__(self, model, max_len: int, buckets=(1, 2, 4, 8, 16), capture: bool = True,
                 lengths=(512, 1024, 2048)):
        self.model = model
        # Transformers renamed past_key_values -> cache (5.2x); support both.
        self.cache_kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        self.max_len = max_len
        self.buckets = tuple(sorted(buckets))
        self.lengths = tuple(sorted({x for x in lengths if x < max_len} | {max_len}))
        self.capture = capture
        self.slots: dict[tuple[int, int], dict] = {}
        for b in self.buckets:
            for length in self.lengths:
                self.slots[(b, length)] = self._make_slot(b, length)

    def bucket_for(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"batch {n} exceeds largest bucket {self.buckets[-1]}")

    def length_for(self, needed: int) -> int:
        for length in self.lengths:
            if length >= needed:
                return length
        return self.lengths[-1]

    # ------------------------------------------------------------------------------------------
    def _make_slot(self, b: int, length: int) -> dict:
        dev = self.model.device
        cache = make_static_cache(self.model, b, length)
        slot = {
            "cache": cache,
            "ids": torch.zeros((b, 1), dtype=torch.long, device=dev),
            "pos": torch.zeros((b, 1), dtype=torch.long, device=dev),
            "cache_pos": torch.zeros((1,), dtype=torch.long, device=dev),
            "mask": torch.zeros((b, length), dtype=torch.long, device=dev),
            "length": length,
            "graph": None,
            "logits": None,
        }
        # Materialise the cache tensors (StaticCache allocates lazily on first use) with a dummy prefill.
        with torch.inference_mode():
            self.model(input_ids=torch.zeros((b, 1), dtype=torch.long, device=dev),
                       cache_position=torch.zeros((1,), dtype=torch.long, device=dev),
                       use_cache=True, **{self.cache_kw: cache})
        if self.capture:
            self._capture(slot)
        return slot

    def _step(self, slot):
        return self.model(input_ids=slot["ids"], position_ids=slot["pos"], attention_mask=slot["mask"],
                          cache_position=slot["cache_pos"], use_cache=True, logits_to_keep=1,
                          **{self.cache_kw: slot["cache"]}).logits

    def _capture(self, slot):
        slot["mask"][:, :2] = 1
        slot["cache_pos"].fill_(1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):  # warm-up on a side stream: allocator and cuBLAS heuristics settle
                self._step(slot)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            slot["logits"] = self._step(slot)
        slot["graph"] = graph

    # ------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def prefill(self, ids: torch.Tensor, mask: torch.Tensor, needed_len: int | None = None):
        """Eager prefill of a left-padded batch into the smallest static cache that holds
        ``needed_len`` (prompt + answer; default: the largest). Returns (slot key, last-position
        logits for the real rows); pass the key to decode()."""
        n, width = ids.shape
        b = self.bucket_for(n)
        key = (b, self.length_for(needed_len or self.max_len))
        slot = self.slots[key]
        if width >= slot["length"]:
            raise ValueError("prompt longer than the static cache")
        pad_rows = b - n
        if pad_rows:
            ids = torch.cat([ids, ids[:1].expand(pad_rows, -1)])
            mask = torch.cat([mask, mask[:1].expand(pad_rows, -1)])
        slot["cache"].reset()
        slot["mask"].zero_()
        slot["mask"][:, :width] = mask
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        # The mask must span the whole static cache: a mask only `width` long would leave the unused
        # (zero-filled) cache slots visible to attention and silently corrupt every token.
        out = self.model(input_ids=ids, attention_mask=slot["mask"], position_ids=pos,
                         cache_position=torch.arange(width, device=ids.device),
                         use_cache=True, logits_to_keep=1, **{self.cache_kw: slot["cache"]})
        slot["next_col"] = width
        slot["next_pos"] = mask.sum(-1, keepdim=True)  # per-row position of the next token
        slot["n"] = n
        return key, out.logits[:n, -1, :]

    @torch.inference_mode()
    def decode(self, key, tokens: torch.Tensor) -> torch.Tensor:
        """One decode step for the batch prefilled into slot ``key``; ``tokens`` holds the real rows."""
        slot = self.slots[key]
        col = slot["next_col"]
        if col >= slot["length"]:
            raise ValueError("static cache full")
        n = slot["n"]
        slot["ids"][:n, 0] = tokens
        slot["ids"][n:, 0] = tokens[:1]
        slot["pos"].copy_(slot["next_pos"])
        slot["cache_pos"].fill_(col)
        for layer in slot["cache"].layers:  # Transformers 5.x writes at its own counter, not cache_position
            if hasattr(layer, "cumulative_length"):
                layer.cumulative_length.fill_(col)
        slot["mask"][:, col] = 1
        if slot["graph"] is not None:
            slot["graph"].replay()
            logits = slot["logits"]
        else:
            logits = self._step(slot)
        slot["next_col"] = col + 1
        slot["next_pos"] += 1
        return logits[:n, -1, :]
