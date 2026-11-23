"""L1: a sparse, fused replacement for vLLM's sampling penalties (repetition, frequency, presence).

vLLM (0.19, vllm/model_executor/layers/utils.py: apply_penalties) builds two DENSE [num_seqs x vocab] int64
histograms of the prompt and output tokens per decode step, then runs element-wise passes over
[num_seqs x vocab] (> 0 masks, the repetition scaling, frequency x counts, presence x mask). At 256 requests and
Qwen's 151,936-token vocabulary each histogram is 311 MB; on the 4 GB laptop these temporaries spill to host
memory (JOURNAL, 23 Nov) and the step time goes from 37 to 345 ms.

The same result needs only the tokens each request has actually seen, i.e. O(num_seqs x tokens) instead of
O(num_seqs x vocab):
  1. sort each row's prompt+output tokens; keep the first of each run (unique tokens), mark padding invalid
  2. one Triton program per row gathers those logits, applies the repetition scaling (divide if > 0, multiply
     otherwise, exactly as vLLM), subtracts frequency x count and presence for tokens seen in the OUTPUT,
     and scatters back. Unique indices per row make the in-place update race-free.
Kernel fusion (one pass over the touched logits, no intermediate tensors in DRAM) + a sparse data structure.

Arguments follow vLLM's apply_penalties: token tensors padded with the value vocab_size.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the torch path below is used
    triton = None


def _unique_rows(tokens: torch.Tensor, vocab: int):
    """Per row: sorted tokens and a mask of first-occurrence, non-padding entries."""
    s, _ = torch.sort(tokens, dim=1)
    first = torch.ones_like(s, dtype=torch.bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    return s, first & (s < vocab)


def _combined(prompt: torch.Tensor, output: torch.Tensor, vocab: int):
    """Unique tokens of prompt + output per row, with the OUTPUT count of each (0 if only in the prompt)."""
    n = output.shape[0]
    both = torch.cat([prompt, output], dim=1)
    s, valid = _unique_rows(both, vocab)
    # output count per unique token: searchsorted into the row's sorted output tokens
    so, _ = torch.sort(output, dim=1)
    lo = torch.searchsorted(so, s, right=False)
    hi = torch.searchsorted(so, s, right=True)
    out_count = (hi - lo).to(torch.float32)
    tok = torch.where(valid, s, torch.zeros_like(s))
    return tok.contiguous(), valid.contiguous(), out_count.contiguous()


if triton is not None:
    @triton.jit
    def _penalty_kernel(logits_ptr, tok_ptr, valid_ptr, cnt_ptr, rep_ptr, freq_ptr, pres_ptr,
                        stride_logits, stride_tok, L, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        rep = tl.load(rep_ptr + row)
        inv_rep = 1.0 / rep
        freq = tl.load(freq_ptr + row)
        pres = tl.load(pres_ptr + row)
        for start in range(0, L, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            inb = offs < L
            ok = tl.load(valid_ptr + row * stride_tok + offs, mask=inb, other=0).to(tl.int1)
            tok = tl.load(tok_ptr + row * stride_tok + offs, mask=inb, other=0)
            cnt = tl.load(cnt_ptr + row * stride_tok + offs, mask=inb, other=0.0)
            ptr = logits_ptr + row * stride_logits + tok
            x = tl.load(ptr, mask=ok, other=0.0)
            x = tl.where(x > 0, x * inv_rep, x * rep)
            x = x - freq * cnt - tl.where(cnt > 0, pres, 0.0)
            tl.store(ptr, x, mask=ok)


def apply_penalties_sparse(logits, prompt_tokens, output_tokens, presence, frequency, repetition):
    """Drop-in for vllm.model_executor.layers.utils.apply_penalties (in place; returns logits)."""
    n, vocab = logits.shape
    tok, valid, cnt = _combined(prompt_tokens, output_tokens, vocab)
    rep = repetition.to(torch.float32).contiguous()
    freq = frequency.to(torch.float32).contiguous()
    pres = presence.to(torch.float32).contiguous()
    if triton is not None and logits.is_cuda and logits.dtype == torch.float32 and logits.is_contiguous():
        _penalty_kernel[(n,)](logits, tok, valid, cnt, rep, freq, pres, logits.stride(0), tok.stride(0),
                              tok.shape[1], BLOCK=256)
        return logits
    # torch path (CPU / other dtypes): the same arithmetic with gather / scatter
    x = logits.gather(1, tok)
    inv = (1.0 / rep)[:, None]
    y = torch.where(x > 0, x * inv, x * rep[:, None])
    y = y - freq[:, None] * cnt - torch.where(cnt > 0, pres[:, None], torch.zeros_like(cnt))
    y = torch.where(valid, y.to(x.dtype), x)
    # Padding / duplicate entries are redirected to the row's first entry and write the SAME value as it
    # (sorted ascending, so entry 0 is a valid token unless the row is empty): duplicate scatter indices
    # then all carry identical values and the result is deterministic.
    fill = torch.where(valid[:, :1], y[:, :1], x[:, :1])
    logits.scatter_(1, torch.where(valid, tok, tok[:, :1]), torch.where(valid, y, fill.expand_as(y)))
    return logits
