"""Continuous (iteration-level) batching on a static KV cache, our own implementation (Orca, OSDI'22).

Static batching makes a new request wait until the slowest member of the running batch finishes
(head-of-line blocking). Continuous batching admits new requests and retires finished ones at
every decode iteration, so a slot never idles while work is waiting.

Layout: one pre-allocated cache of S slots x L columns. All active sequences write their next
token at one SHARED column c, which advances by one per iteration, so every decode step has the
same shapes and can be replayed as a CUDA graph (servers/graph_decoder.py idea). Each slot owns a
window of columns ending at c:
  * admission: a new prompt of n tokens is prefilled on its own (batch 1, default dynamic cache,
    positions 0..n-1) and its keys/values are copied into its slot at columns [c-n, c). The slot's
    attention mask covers exactly its window, so whatever an earlier occupant left is invisible;
  * positions are per sequence (position_ids), so rotary embeddings stay correct even though
    physical columns are shared;
  * compaction: when c reaches L, every window is copied (one strided copy per layer) so that they
    end at c' = max(longest window, L/2), leaving room both to grow and to admit long prompts.
What it does not do (vLLM does): paged blocks, prefix sharing, chunked prefill. Prompts are
prefilled whole, between decode iterations, up to a per-iteration prompt-token budget.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import torch

from graph_decoder import make_static_cache


@dataclass
class Seq:
    job: object  # opaque handle for the caller (the server's Job)
    slot: int
    start: int  # first cache column of this sequence's window
    pos: int  # logical position of the next token
    last_token: int
    produced: int = 1  # the prefill already produced the first token
    tokens: list = field(default_factory=list)


class ContinuousBatcher:
    def __init__(self, model, slots: int = 16, max_len: int = 2048, capture: bool = True):
        self.model = model
        self.cache_kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        self.S, self.L = slots, max_len
        self.reserve = max_len // 2  # c is kept >= this after compaction, so long prompts can be admitted
        dev = model.device
        self.cache = make_static_cache(model, slots, max_len)
        with torch.inference_mode():  # materialise the lazily allocated static cache
            model(input_ids=torch.zeros((slots, 1), dtype=torch.long, device=dev),
                  cache_position=torch.zeros((1,), dtype=torch.long, device=dev), use_cache=True,
                  **{self.cache_kw: self.cache})
        self.ids = torch.zeros((slots, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros((slots, 1), dtype=torch.long, device=dev)
        self.cache_pos = torch.zeros((1,), dtype=torch.long, device=dev)
        self.mask = torch.zeros((slots, max_len), dtype=torch.long, device=dev)
        self.c = self.reserve
        self.seqs: list[Seq | None] = [None] * slots
        self.graph = None
        self.logits = None
        self.compactions = 0
        if capture:
            self._capture()

    # ------------------------------------------------------------------------------------------
    def _step_eager(self):
        return self.model(input_ids=self.ids, position_ids=self.pos, attention_mask=self.mask,
                          cache_position=self.cache_pos, use_cache=True, logits_to_keep=1,
                          **{self.cache_kw: self.cache}).logits

    @torch.inference_mode()
    def _capture(self):
        self.mask[:, self.c] = 1
        self._set_write_column(self.c)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                self._set_write_column(self.c)
                self._step_eager()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        self._set_write_column(self.c)
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.logits = self._step_eager()
        self.mask.zero_()
        for layer in self._layers():  # capture-time warm-up wrote junk at column c; no slot can see it
            layer.keys[:, :, self.c].zero_()
            layer.values[:, :, self.c].zero_()

    # ------------------------------------------------------------------------------------------
    @property
    def active(self) -> list[Seq]:
        return [s for s in self.seqs if s is not None]

    def free_slots(self) -> int:
        return sum(1 for s in self.seqs if s is None)

    def can_admit(self, n_prompt: int) -> bool:
        if self.free_slots() == 0 or n_prompt >= self.L:
            return False
        return n_prompt <= self.c or not self.active  # an empty batch can move c anywhere

    def _layers(self):
        return self.cache.layers

    @torch.inference_mode()
    def _set_write_column(self, col: int):
        """Where the next decode step writes its keys/values. Transformers 4.x takes cache_position;
        5.x ignores it and writes at each layer's own cumulative_length counter, so set both. The
        counter is a device tensor updated in place, so a captured graph sees the new value."""
        self.cache_pos.fill_(col)
        for layer in self._layers():
            if hasattr(layer, "cumulative_length"):
                layer.cumulative_length.fill_(col)

    @torch.inference_mode()
    def admit(self, job, prompt_ids: list[int]) -> tuple[Seq, int]:
        """Prefill one prompt into a free slot; returns (sequence, first generated token)."""
        n = len(prompt_ids)
        if not self.active:
            self.c = max(self.reserve, n)
        slot = self.seqs.index(None)
        ids = torch.tensor([prompt_ids], device=self.model.device)
        out = self.model(input_ids=ids, use_cache=True)
        dyn = getattr(out, self.cache_kw)
        lo = self.c - n
        for dst, src in zip(self._layers(), dyn.layers):
            dst.keys[slot, :, lo:self.c].copy_(src.keys[0, :, :n])
            dst.values[slot, :, lo:self.c].copy_(src.values[0, :, :n])
        self.mask[slot].zero_()
        self.mask[slot, lo:self.c] = 1
        first = int(out.logits[0, -1].argmax())
        seq = Seq(job, slot, lo, n, first, tokens=[first])
        self.seqs[slot] = seq
        return seq, first

    def window(self, seq: Seq) -> int:
        return self.c - seq.start

    def retire(self, seq: Seq):
        self.seqs[seq.slot] = None
        self.mask[seq.slot].zero_()

    def make_room(self, n_prompt: int) -> bool:
        """A waiting prompt longer than the columns before c: compact early so windows end at
        max(longest window, n_prompt), if that still fits. Returns whether the prompt now fits."""
        if n_prompt <= self.c or not self.active:
            return True
        width = max(self.c - s.start for s in self.active)
        target = max(width, n_prompt)
        if target >= self.L:
            return False
        self._compact(target)
        return True

    @torch.inference_mode()
    def _compact(self, target: int | None = None):
        """Move every window so it ends at c' = max(longest window, reserve or target); one copy
        per layer for all slots at once."""
        width = max(self.c - s.start for s in self.active)
        if width >= self.L:
            raise RuntimeError("a sequence filled the whole static cache")
        new_c = max(width, target if target is not None else self.reserve)
        src, dst = slice(self.c - width, self.c), slice(new_c - width, new_c)
        for layer in self._layers():
            layer.keys[:, :, dst] = layer.keys[:, :, src].clone()
            layer.values[:, :, dst] = layer.values[:, :, src].clone()
        moved = self.mask[:, src].clone()
        self.mask.zero_()
        self.mask[:, dst] = moved
        shift = self.c - new_c
        for s in self.active:
            s.start -= shift
        self.c = new_c
        self.compactions += 1

    @torch.inference_mode()
    def step(self) -> list[tuple[Seq, int]]:
        """One decode iteration for every active sequence; returns (sequence, new token) pairs."""
        if self.c >= self.L:
            self._compact()
        act = self.active
        # A window that would outgrow the cache is a caller error; finish it before (see window()).
        for s in act:
            self.ids[s.slot, 0] = s.last_token
            self.pos[s.slot, 0] = s.pos
            self.mask[s.slot, self.c] = 1
        for i, s in enumerate(self.seqs):
            if s is None:  # an empty slot attends only to its own column: no all-masked rows (NaN)
                self.ids[i, 0] = 0
                self.pos[i, 0] = 0
                self.mask[i].zero_()
                self.mask[i, self.c] = 1
        self._set_write_column(self.c)
        if self.graph is not None:
            self.graph.replay()
            logits = self.logits
        else:
            logits = self._step_eager()
        toks = logits[:, -1, :].argmax(-1).tolist()
        self.c += 1
        out = []
        for s in act:
            t = toks[s.slot]
            s.last_token, s.pos, s.produced = t, s.pos + 1, s.produced + 1
            s.tokens.append(t)
            out.append((s, t))
        return out
