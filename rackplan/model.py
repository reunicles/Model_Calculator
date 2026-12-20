"""Layer-typed model description.

A model is a list of layers. Each layer has an attention block and a
feed-forward block, and each block type knows its own weights, FLOPs and
cache footprint. FLOPs count 2 per multiply-accumulate throughout.

Attention block types:

* ``FullAttention``   - multi-head / grouped-query attention, optional sliding window
* ``LatentAttention`` - multi-head latent attention (MLA), optionally with a
                        DeepSeek-style sparse-attention indexer (DSA) that picks
                        the top-k past tokens to attend to
* ``CompressedAttention`` - DeepSeek V4's compressed attention: a sliding window
                        plus KV compressed ``ratio``:1, either attended densely
                        (HCA) or through a top-k indexer (CSA)
* ``LinearAttention`` - recurrent linear attention (Gated DeltaNet, Kimi Delta
                        Attention): a fixed-size state per sequence, no KV cache
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .precision import PrecisionPlan


# --------------------------------------------------------------------------- attention


@dataclass
class Indexer:
    """Sparse-attention indexer (DSA): scores every cached token, keeps top-k."""

    heads: int
    head_dim: int
    topk: int
    params: int
    caches_keys: bool = True  # False when the layer reuses another layer's top-k

    def flops(self, n_candidates: float) -> float:
        return 2.0 * self.heads * self.head_dim * n_candidates if self.caches_keys else 0.0


@dataclass
class FullAttention:
    params: int
    heads: int
    kv_heads: int
    head_dim: int
    window: int | None = None
    kind: str = "gqa"

    def _attended(self, context: float) -> float:
        return min(context, self.window) if self.window else context

    def cache_elems_per_token(self) -> float:
        return 0.0 if self.window else 2.0 * self.kv_heads * self.head_dim

    def fixed_cache_bytes(self, p: PrecisionPlan) -> float:
        if self.window:
            return self.window * 2.0 * self.kv_heads * self.head_dim * p.kv_cache.bytes
        return 0.0

    def decode_read_bytes(self, context: float, p: PrecisionPlan) -> float:
        return self._attended(context) * 2.0 * self.kv_heads * self.head_dim * p.kv_cache.bytes

    def decode_flops(self, context: float) -> float:
        return 4.0 * self.heads * self.head_dim * self._attended(context)

    def prefill_flops(self, length: float) -> float:
        # causal: token i attends to min(i, window) tokens
        if self.window and length > self.window:
            attended = self.window * (length - self.window / 2)
        else:
            attended = length * length / 2
        return 4.0 * self.heads * self.head_dim * attended


@dataclass
class LatentAttention:
    params: int
    heads: int
    kv_lora_rank: int
    rope_dim: int
    qk_nope_dim: int
    v_dim: int
    indexer: Indexer | None = None
    kind: str = "mla"

    def _attended(self, context: float) -> float:
        return min(context, self.indexer.topk) if self.indexer else context

    def cache_elems_per_token(self) -> float:
        elems = self.kv_lora_rank + self.rope_dim
        if self.indexer and self.indexer.caches_keys:
            elems += self.indexer.head_dim
        return elems

    def fixed_cache_bytes(self, p: PrecisionPlan) -> float:
        return 0.0

    def decode_read_bytes(self, context: float, p: PrecisionPlan) -> float:
        latent = self._attended(context) * (self.kv_lora_rank + self.rope_dim)
        index = context * self.indexer.head_dim if self.indexer and self.indexer.caches_keys else 0.0
        return (latent + index) * p.kv_cache.bytes

    def decode_flops(self, context: float) -> float:
        # weight-absorbed MLA: scores over (rank + rope), values over rank
        per_token = 2.0 * self.heads * (2 * self.kv_lora_rank + self.rope_dim)
        idx = self.indexer.flops(context) if self.indexer else 0.0
        return per_token * self._attended(context) + idx

    def prefill_flops(self, length: float) -> float:
        per_pair = 2.0 * self.heads * (self.qk_nope_dim + self.rope_dim + self.v_dim)
        if self.indexer and length > self.indexer.topk:
            k = self.indexer.topk
            attended = k * (length - k / 2)
        else:
            attended = length * length / 2
        idx = self.indexer.flops(1.0) * length * length / 2 if self.indexer else 0.0
        return per_pair * attended + idx


@dataclass
class CompressedAttention:
    params: int
    heads: int
    head_dim: int
    ratio: int  # tokens per compressed KV entry; 0 = window only
    window: int
    indexer: Indexer | None = None
    kind: str = "csa"

    def _compressed(self, context: float) -> float:
        return context / self.ratio if self.ratio else 0.0

    def _attended(self, context: float) -> float:
        comp = self._compressed(context)
        if self.indexer:
            comp = min(comp, self.indexer.topk)
        return min(context, self.window) + comp

    def cache_elems_per_token(self) -> float:
        if not self.ratio:
            return 0.0
        elems = self.head_dim / self.ratio
        if self.indexer:
            elems += self.indexer.head_dim / self.ratio
        return elems

    def fixed_cache_bytes(self, p: PrecisionPlan) -> float:
        return self.window * self.head_dim * p.kv_cache.bytes

    def decode_read_bytes(self, context: float, p: PrecisionPlan) -> float:
        elems = self._attended(context) * self.head_dim
        if self.indexer:
            elems += self._compressed(context) * self.indexer.head_dim
        return elems * p.kv_cache.bytes

    def decode_flops(self, context: float) -> float:
        idx = self.indexer.flops(self._compressed(context)) if self.indexer else 0.0
        return 4.0 * self.heads * self.head_dim * self._attended(context) + idx

    def prefill_flops(self, length: float) -> float:
        # integrate decode cost over positions (cost is piecewise linear in position)
        steps = 64
        total = 0.0
        for i in range(steps):
            pos = (i + 0.5) * length / steps
            total += self.decode_flops(pos)
        return total * length / steps


@dataclass
class LinearAttention:
    params: int
    heads: int  # value heads (one state matrix each)
    key_dim: int
    value_dim: int
    conv_channels: int = 0
    conv_kernel: int = 4
    kind: str = "linear"

    def cache_elems_per_token(self) -> float:
        return 0.0

    def state_elems(self) -> float:
        return self.heads * self.key_dim * self.value_dim

    def fixed_cache_bytes(self, p: PrecisionPlan) -> float:
        conv = self.conv_channels * (self.conv_kernel - 1) * p.kv_cache.bytes
        return self.state_elems() * p.state.bytes + conv

    def decode_read_bytes(self, context: float, p: PrecisionPlan) -> float:
        return 2.0 * self.state_elems() * p.state.bytes  # read and write back the state

    def decode_flops(self, context: float) -> float:
        return 6.0 * self.state_elems()  # decay + rank-1 update + readout

    def prefill_flops(self, length: float) -> float:
        return self.decode_flops(0) * length


Attention = FullAttention | LatentAttention | CompressedAttention | LinearAttention


# --------------------------------------------------------------------------- feed-forward


@dataclass
class DenseFFN:
    params: int
    kind: str = "dense"

    @property
    def active_params(self) -> int:
        return self.params

    expert_params_total = 0


@dataclass
class MoEFFN:
    n_experts: int
    top_k: int
    params_per_expert: int
    shared_params: int  # shared experts, router, latent projections: used by every token
    kind: str = "moe"

    @property
    def expert_params_total(self) -> int:
        return self.n_experts * self.params_per_expert

    @property
    def params(self) -> int:
        return self.expert_params_total + self.shared_params

    @property
    def active_params(self) -> int:
        return self.top_k * self.params_per_expert + self.shared_params

    def experts_touched(self, tokens: float) -> float:
        """Expected distinct experts hit by `tokens` tokens (uniform routing)."""
        miss = (1.0 - self.top_k / self.n_experts) ** tokens
        return self.n_experts * (1.0 - miss)


FFN = DenseFFN | MoEFFN


# --------------------------------------------------------------------------- model


@dataclass
class Layer:
    attention: Attention
    ffn: FFN
    norm_params: int = 0

    @property
    def params(self) -> int:
        return self.attention.params + self.ffn.params + self.norm_params


@dataclass
class Model:
    name: str
    repo: str
    hidden_size: int
    layers: list[Layer]
    embedding_params: int
    head_params: int
    mtp_params: int = 0  # multi-token-prediction layers: stored, not on the main decode path
    other_params: int = 0  # vision tower, final norm and anything else counted in the checkpoint
    notes: list[str] = field(default_factory=list)

    # ---- parameter counts
    @property
    def total_params(self) -> int:
        return (
            sum(layer.params for layer in self.layers)
            + self.embedding_params
            + self.head_params
            + self.mtp_params
            + self.other_params
        )

    @property
    def active_params(self) -> int:
        """Parameters used per token on the main path (excludes embeddings lookup and MTP)."""
        return (
            sum(l.attention.params + l.ffn.active_params + l.norm_params for l in self.layers)
            + self.head_params
        )

    @property
    def routed_expert_params(self) -> int:
        return sum(l.ffn.expert_params_total for l in self.layers)

    # ---- memory
    def weight_bytes(self, p: PrecisionPlan) -> float:
        experts = self.routed_expert_params
        mtp_experts = self.mtp_params * self._expert_fraction()
        non_expert = self.total_params - experts - self.embedding_params - self.head_params
        return (
            (experts + mtp_experts) * p.experts.bytes
            + (non_expert - mtp_experts) * p.weights.bytes
            + (self.embedding_params + self.head_params) * p.embeddings.bytes
        )

    def mtp_weight_bytes(self, p: PrecisionPlan) -> float:
        f = self._expert_fraction()
        return self.mtp_params * (f * p.experts.bytes + (1 - f) * p.weights.bytes)

    def _expert_fraction(self) -> float:
        main = sum(l.params for l in self.layers)
        return self.routed_expert_params / main if main else 0.0

    def kv_bytes_per_token(self, p: PrecisionPlan) -> float:
        return sum(l.attention.cache_elems_per_token() for l in self.layers) * p.kv_cache.bytes

    def fixed_cache_bytes_per_seq(self, p: PrecisionPlan) -> float:
        return sum(l.attention.fixed_cache_bytes(p) for l in self.layers)

    def cache_bytes_per_seq(self, context: float, p: PrecisionPlan) -> float:
        return context * self.kv_bytes_per_token(p) + self.fixed_cache_bytes_per_seq(p)

    # ---- per-token work
    def linear_flops_per_token(self) -> float:
        return 2.0 * self.active_params

    def decode_attention_flops(self, context: float) -> float:
        return sum(l.attention.decode_flops(context) for l in self.layers)

    def decode_cache_read_bytes(self, context: float, p: PrecisionPlan) -> float:
        return sum(l.attention.decode_read_bytes(context, p) for l in self.layers)

    def prefill_flops(self, length: float) -> float:
        attn = sum(l.attention.prefill_flops(length) for l in self.layers)
        return self.linear_flops_per_token() * length + attn

    def moe_layers(self) -> list[MoEFFN]:
        return [l.ffn for l in self.layers if isinstance(l.ffn, MoEFFN)]

    def attention_mix(self) -> dict[str, int]:
        mix: dict[str, int] = {}
        for l in self.layers:
            kind = l.attention.kind
            mix[kind] = mix.get(kind, 0) + 1
        return mix
