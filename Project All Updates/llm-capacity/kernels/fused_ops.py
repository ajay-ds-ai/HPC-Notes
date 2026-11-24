"""M2: fused Triton versions of the Qwen2 decode step's element-wise chains (kernel fusion, course W12 / W1-2).

  rmsnorm    Hugging Face's Qwen2RMSNorm runs ~7 kernels (fp32 upcast, square, mean, +eps, rsqrt, multiply,
             downcast, x weight), each a full read and write of the activations. One program per row does it
             in registers: read x once, write once.
  silu_mul   act(gate) * up: 2 kernels -> 1.

Both follow Hugging Face's rounding order exactly (normalise in fp32, cast to the input dtype, then multiply by
the weight; SiLU in fp32, cast, then multiply), so fused and unfused outputs can match bit for bit.
`patch_qwen2()` swaps them into transformers' Qwen2 modules; `unpatch_qwen2()` restores the originals.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, d, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < d
    x = tl.load(x_ptr + row * d + offs, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / d
    xn = (x * tl.math.rsqrt(var + eps)).to(tl.float16)
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    tl.store(y_ptr + row * d + offs, (w * xn).to(tl.float16), mask=m)


@triton.jit
def _silu_mul_kernel(g_ptr, u_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, (s * u).to(tl.float16), mask=m)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    d = x.shape[-1]
    x2 = x.contiguous().view(-1, d)
    y = torch.empty_like(x2)
    _rmsnorm_kernel[(x2.shape[0],)](x2, weight, y, d, eps, BLOCK=triton.next_power_of_2(d))
    return y.view_as(x)


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g, u = gate.contiguous(), up.contiguous()
    y = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[(triton.cdiv(n, 1024),)](g, u, y, n, BLOCK=1024)
    return y


_ORIG = {}


def patch_qwen2():
    from transformers.models.qwen2 import modeling_qwen2 as mq
    if _ORIG:
        return
    _ORIG["norm"], _ORIG["mlp"] = mq.Qwen2RMSNorm.forward, mq.Qwen2MLP.forward

    def norm_forward(self, hidden_states):
        if hidden_states.dtype != torch.float16 or not hidden_states.is_cuda:
            return _ORIG["norm"](self, hidden_states)
        return rmsnorm(hidden_states, self.weight, self.variance_epsilon)

    def mlp_forward(self, x):
        if x.dtype != torch.float16 or not x.is_cuda:
            return _ORIG["mlp"](self, x)
        return self.down_proj(silu_mul(self.gate_proj(x), self.up_proj(x)))

    mq.Qwen2RMSNorm.forward, mq.Qwen2MLP.forward = norm_forward, mlp_forward


def unpatch_qwen2():
    from transformers.models.qwen2 import modeling_qwen2 as mq
    if _ORIG:
        mq.Qwen2RMSNorm.forward, mq.Qwen2MLP.forward = _ORIG.pop("norm"), _ORIG.pop("mlp")
