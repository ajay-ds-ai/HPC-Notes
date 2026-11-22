"""First-principles model and hardware specifications.

Everything here is derived from published architecture configs and datasheets, not from
measurements. The measured quantities live in ``model.py`` (calibration) so the two can be
compared: the gap between a roofline bound and a measurement is itself a finding.
"""
from __future__ import annotations

from dataclasses import dataclass

GiB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    """Decoder-only transformer shape (values from the model's Hugging Face config.json)."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab: int
    tied_embeddings: bool

    @property
    def params_per_layer(self) -> int:
        # Q and O projections are d_model x (n_heads*head_dim); K and V use the (smaller) GQA width.
        attn = 2 * self.d_model * self.n_heads * self.head_dim + 2 * self.d_model * self.n_kv_heads * self.head_dim
        mlp = 3 * self.d_model * self.d_ff  # SwiGLU: gate, up, down
        return attn + mlp

    @property
    def params_non_embedding(self) -> int:
        return self.n_layers * self.params_per_layer

    @property
    def params_lm_head(self) -> int:
        return self.vocab * self.d_model

    @property
    def params_total(self) -> int:
        emb = self.vocab * self.d_model
        return self.params_non_embedding + emb + (0 if self.tied_embeddings else self.params_lm_head)

    def kv_bytes_per_token(self, dtype_bytes: float = 2) -> float:
        """2 (K and V) x layers x KV heads x head dim x bytes per value."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * dtype_bytes

    def weight_bytes_read_per_decode_step(self, dtype_bytes: float = 2) -> float:
        """Bytes streamed from DRAM per decode iteration (all layers + LM head; embedding lookup is negligible)."""
        return (self.params_non_embedding + self.params_lm_head) * dtype_bytes

    def prefill_flops_per_token(self, context: int) -> float:
        """Forward FLOPs per prompt token: 2*N for the GEMMs plus causal attention (avg context/2)."""
        attn = 4 * self.n_layers * self.n_heads * self.head_dim * (context / 2)
        return 2 * self.params_non_embedding + attn

    def decode_flops_per_token(self, context: int) -> float:
        attn = 4 * self.n_layers * self.n_heads * self.head_dim * context
        return 2 * (self.params_non_embedding + self.params_lm_head) + attn


@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_fp16_tensor_flops: float  # dense, at boost clock
    mem_bw_bytes: float  # theoretical DRAM bandwidth
    mem_bytes: float
    tdp_w: float
    sm_count: int
    compute_capability: str

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity (FLOP/byte) where the roofline turns from memory- to compute-bound."""
        return self.peak_fp16_tensor_flops / self.mem_bw_bytes


# Qwen2.5 family (config.json on the Hugging Face Hub).
QWEN25 = {
    "Qwen/Qwen2.5-0.5B-Instruct": ModelSpec("Qwen2.5-0.5B", 24, 896, 14, 2, 64, 4864, 151936, True),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelSpec("Qwen2.5-1.5B", 28, 1536, 12, 2, 128, 8960, 151936, True),
    "Qwen/Qwen2.5-3B-Instruct": ModelSpec("Qwen2.5-3B", 36, 2048, 16, 2, 128, 11008, 151936, True),
    "Qwen/Qwen2.5-7B-Instruct": ModelSpec("Qwen2.5-7B", 28, 3584, 28, 4, 128, 18944, 152064, False),
}

# NVIDIA datasheet values. Peak is dense FP16 tensor throughput with FP32 accumulation, the mode
# PyTorch uses for FP16 GEMMs. Tesla parts run it at full rate (T4: 65 TFLOP/s); GeForce Ampere runs it
# at half the FP16-accumulate rate: 80 tensor cores x 256 FLOP/clk x 1.485 GHz / 2 = 15.2 TFLOP/s for the
# RTX 3050 Ti Laptop (boost clock varies with the laptop's power limit). Bandwidth: 128-bit GDDR6 at 12 Gb/s.
GPUS = {
    "T4": GPUSpec("Tesla T4", 65e12, 320e9, 15.0 * GiB, 70, 40, "7.5"),
    "RTX3050TiLaptop": GPUSpec("RTX 3050 Ti Laptop", 15.2e12, 192e9, 4.0 * GiB, 60, 20, "8.6"),
}


def kv_cache_tokens(kv_cache_bytes: float, model: ModelSpec, dtype_bytes: float = 2) -> int:
    return int(kv_cache_bytes // model.kv_bytes_per_token(dtype_bytes))


def decode_step_floor_s(model: ModelSpec, gpu: GPUSpec, batch: int, context: int, dtype_bytes: float = 2) -> float:
    """Roofline lower bound for one decode iteration: max(memory time, compute time)."""
    bytes_moved = model.weight_bytes_read_per_decode_step(dtype_bytes) + batch * context * model.kv_bytes_per_token(dtype_bytes)
    flops = batch * model.decode_flops_per_token(context)
    return max(bytes_moved / gpu.mem_bw_bytes, flops / gpu.peak_fp16_tensor_flops)


def decode_arithmetic_intensity(model: ModelSpec, batch: int, context: int, dtype_bytes: float = 2) -> float:
    bytes_moved = model.weight_bytes_read_per_decode_step(dtype_bytes) + batch * context * model.kv_bytes_per_token(dtype_bytes)
    return batch * model.decode_flops_per_token(context) / bytes_moved


def prefill_floor_s(model: ModelSpec, gpu: GPUSpec, tokens: int) -> float:
    return tokens * model.prefill_flops_per_token(tokens) / gpu.peak_fp16_tensor_flops


# ------------------------------------------------------------------------------------------
# Tensor parallelism over PCIe: the "network roofline" of a TP layer (Megatron-style split)
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LinkSpec:
    name: str
    bw_bytes: float  # sustained all-reduce bus bandwidth per direction
    latency_s: float  # per all-reduce launch + synchronisation latency


# Kaggle's 2xT4 sit on PCIe 3.0 x16 (15.75 GB/s theoretical per direction). Without peer-to-peer,
# NCCL stages through host memory, roughly halving it. Both are assumptions to be checked against
# E11; the latency is a typical small-message NCCL all-reduce over PCIe.
LINKS = {
    "pcie3_p2p": LinkSpec("PCIe 3.0 x16, peer-to-peer", 12e9, 25e-6),
    "pcie3_host": LinkSpec("PCIe 3.0 x16, via host memory", 6e9, 40e-6),
}


def tp_allreduce_bytes_per_token(model: ModelSpec, dtype_bytes: float = 2) -> float:
    """Megatron TP needs two all-reduces of the hidden state per layer (after attention and after the MLP)."""
    return 2 * model.n_layers * model.d_model * dtype_bytes


def tp_comm_time_s(model: ModelSpec, link: LinkSpec, tokens: int, n_gpus: int = 2) -> float:
    """Ring all-reduce: each GPU moves 2(n-1)/n of the message; 2 x layers all-reduces per forward pass."""
    n_allreduce = 2 * model.n_layers
    bytes_moved = tp_allreduce_bytes_per_token(model) * tokens * 2 * (n_gpus - 1) / n_gpus
    return n_allreduce * link.latency_s + bytes_moved / link.bw_bytes


def tp_communication_intensity(model: ModelSpec, n_gpus: int = 2) -> float:
    """FLOPs per byte sent over the link, per token: the x-axis of a network roofline."""
    flops = 2 * model.params_non_embedding / n_gpus
    return flops / (tp_allreduce_bytes_per_token(model) * 2 * (n_gpus - 1) / n_gpus)


def tp_predicted_speedup(model: ModelSpec, link: LinkSpec, single_gpu_time_s: float, tokens: int,
                         n_gpus: int = 2, parallel_fraction: float = 1.0) -> float:
    """Speed-up of one forward pass of `tokens` tokens: the parallel part splits n ways, the rest
    (parallel_fraction < 1: sampling, scheduling) does not, and the all-reduces are added on top."""
    t = single_gpu_time_s * (parallel_fraction / n_gpus + (1 - parallel_fraction)) + tp_comm_time_s(model, link, tokens, n_gpus)
    return single_gpu_time_s / t
