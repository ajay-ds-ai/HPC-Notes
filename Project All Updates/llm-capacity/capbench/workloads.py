"""Request generators with controlled input length, output length, and prefix reuse.

Design rules (each one fixes a flaw found in the smoke-test campaign):
  * Output length is set per request (``ignore_eos`` + ``min_tokens`` = ``max_tokens``), so
    tokens/s and requests/s compare across configurations. Earlier runs let EOS decide (60-104
    tokens per answer), which confounded throughput with answer length. Lengths are either fixed or
    drawn deterministically from a uniform range: the range matters for static batching, which
    must wait for the longest answer in each batch.
  * Every prompt carries a salt derived from (run id, level, request index), so no two levels or
    repeats share uncached content by accident. The first long-unique run reused prompts across
    levels and silently hit the prefix cache.
  * Prefix reuse is a parameter (``reuse``): the fraction of requests that start with the run's
    shared document. reuse=1 is the best case for prefix caching, reuse=0 the worst case; anything
    in between models real traffic.
  * Prompt length is set in tokens, not words, using the server's own tokenizer when available.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

WORDS = ("revenue cost region growth policy vendor audit risk budget hiring churn margin forecast "
         "contract compliance invoice supplier backlog inventory capacity incident outage ticket "
         "escalation customer partner quarter target variance headcount payroll training").split()
QUESTIONS = [
    "How do I reset my VPN password?",
    "What is the leave policy for new joiners?",
    "Summarise the steps to raise an IT ticket.",
    "Who approves travel requests above budget?",
    "Explain what a service-level agreement is in two lines.",
    "What should I do if my laptop is stolen?",
    "How are quarterly targets set for the sales team?",
    "List three ways to reduce cloud spend.",
]


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    kind: str  # "chat" | "doc" | "dataset"
    input_tokens: int = 0  # target prompt length for "doc" (ignored for "chat")
    output_tokens: int = 128  # fixed output length, or the maximum when output_tokens_min > 0
    output_tokens_min: int = 0  # > 0: each request draws its length uniformly from [min, output_tokens]
    reuse: float = 0.0  # fraction of "doc" requests that share the run's document
    dataset_path: str | None = None  # ShareGPT-style JSON for "dataset"

    @classmethod
    def from_dict(cls, d: dict) -> "WorkloadSpec":
        return cls(**d)


class TokenCounter:
    """Counts tokens with the server's /tokenize endpoint, falling back to a words-based estimate."""

    def __init__(self, tokenize_fn=None, tokens_per_word: float = 1.9):
        self._fn = tokenize_fn
        self.tokens_per_word = tokens_per_word  # synthetic words like "audit417" are ~2 tokens

    def count(self, text: str) -> int:
        if self._fn is not None:
            try:
                return int(self._fn(text))
            except Exception:
                self._fn = None
        return int(round(len(text.split()) * self.tokens_per_word))


def _rng(*parts) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _document(rnd: random.Random, n_words: int) -> str:
    return " ".join(f"{rnd.choice(WORDS)}{rnd.randint(0, 999)}" for _ in range(n_words))


def fit_document(seed_parts: tuple, target_tokens: int, counter: TokenCounter, tail: str) -> str:
    """A synthetic document whose prompt (document + tail) is within ~1% of ``target_tokens``."""
    n = max(int(target_tokens / counter.tokens_per_word), 1)
    for _ in range(6):
        text = _document(_rng(*seed_parts), n) + tail
        have = counter.count(text)
        if abs(have - target_tokens) <= max(4, target_tokens // 100):
            return text
        n = max(1, int(round(n * target_tokens / max(have, 1))))
    return text


class RequestFactory:
    """Builds the chat messages for request i of a level, deterministically from the run id."""

    def __init__(self, spec: WorkloadSpec, run_id: str, counter: TokenCounter | None = None):
        self.spec = spec
        self.run_id = run_id
        self.counter = counter or TokenCounter()
        self._shared_doc: str | None = None
        self._dataset: list[str] | None = None
        if spec.kind == "dataset":
            self._dataset = load_sharegpt_prompts(Path(spec.dataset_path))

    def shared_document(self) -> str:
        if self._shared_doc is None:
            self._shared_doc = fit_document((self.run_id, "shared"), self.spec.input_tokens - 24, self.counter, "")
        return self._shared_doc

    def output_tokens(self, level: str, i: int) -> int:
        s = self.spec
        if s.output_tokens_min <= 0:
            return s.output_tokens
        return _rng(self.run_id, level, i, "osl").randint(s.output_tokens_min, s.output_tokens)

    def build(self, level: str, i: int) -> tuple[list[dict], dict]:
        """Returns (messages, tags). Tags are logged with the request for per-class analysis."""
        msgs, tags = self._build(level, i)
        tags["max_tokens"] = self.output_tokens(level, i)
        return msgs, tags

    def _build(self, level: str, i: int) -> tuple[list[dict], dict]:
        s = self.spec
        rnd = _rng(self.run_id, level, i)
        q = QUESTIONS[rnd.randrange(len(QUESTIONS))]
        salt = f"[req {self.run_id}-{level}-{i}]"
        if s.kind == "chat":
            return [{"role": "user", "content": f"{salt} {q}"}], {"shared": False}
        if s.kind == "doc":
            tail = f"\n\n{salt} Summarise the document above in three bullet points."
            if rnd.random() < s.reuse:
                # Shared document first, unique salt last, so the whole document is a cacheable prefix.
                return [{"role": "user", "content": self.shared_document() + tail}], {"shared": True}
            doc = fit_document((self.run_id, level, i), s.input_tokens - 24, self.counter, "")
            return [{"role": "user", "content": doc + tail}], {"shared": False}
        if s.kind == "dataset":
            prompt = self._dataset[rnd.randrange(len(self._dataset))]
            return [{"role": "user", "content": f"{salt} {prompt}"}], {"shared": False}
        raise ValueError(s.kind)


class MixFactory:
    """A weighted mix of workloads (e.g. 80% chat, 20% document Q&A). Each request's class is drawn
    deterministically from (run id, level, index), so a mixed run is reproducible like any other.
    Tags carry the class, so latency can be split per class in the analysis."""

    def __init__(self, parts: list[tuple[WorkloadSpec, float]], run_id: str, counter: "TokenCounter | None" = None):
        total = sum(w for _, w in parts)
        self.parts = [(RequestFactory(spec, run_id, counter), w / total) for spec, w in parts]
        self.run_id = run_id
        self.spec = WorkloadSpec("mix:" + ",".join(f"{s.name}:{w:g}" for s, w in parts), "mix",
                                 output_tokens=max(s.output_tokens for s, _ in parts))

    def build(self, level: str, i: int) -> tuple[list[dict], dict]:
        u = _rng(self.run_id, level, i, "class").random()
        acc = 0.0
        for factory, w in self.parts:
            acc += w
            if u < acc or factory is self.parts[-1][0]:
                msgs, tags = factory.build(level, i)
                tags["class"] = factory.spec.name
                return msgs, tags
        raise AssertionError("unreachable")


def parse_mix(text: str) -> list[tuple[WorkloadSpec, float]]:
    """'chat-varlen:0.8,doc1500-reuse50:0.2' -> [(spec, 0.8), (spec, 0.2)]"""
    parts = []
    for item in text.split(","):
        name, _, weight = item.partition(":")
        parts.append((STANDARD[name.strip()], float(weight or 1)))
    return parts


def load_sharegpt_prompts(path: Path, min_chars: int = 16) -> list[str]:
    """First human turn of each conversation in a ShareGPT-format JSON file."""
    data = json.loads(path.read_text())
    prompts = []
    for conv in data:
        turns = conv.get("conversations") or conv.get("items") or []
        for t in turns:
            if t.get("from") in ("human", "user") and len(t.get("value", "")) >= min_chars:
                prompts.append(t["value"])
                break
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


# Workloads used in the protocol (PROTOCOL.md). Names are referenced by the experiment configs.
STANDARD = {
    "chat": WorkloadSpec("chat", "chat", output_tokens=128),
    "chat-varlen": WorkloadSpec("chat-varlen", "chat", output_tokens=256, output_tokens_min=16),
    "doc1500-unique": WorkloadSpec("doc1500-unique", "doc", input_tokens=1500, output_tokens=128, reuse=0.0),
    "doc1500-reuse50": WorkloadSpec("doc1500-reuse50", "doc", input_tokens=1500, output_tokens=128, reuse=0.5),
    "doc1500-reuse100": WorkloadSpec("doc1500-reuse100", "doc", input_tokens=1500, output_tokens=128, reuse=1.0),
}
