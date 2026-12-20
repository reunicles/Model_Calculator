"""Speed-of-light inference planner for one rack.

The model is spread over ``n`` GPUs of the rack (one *replica*): routed
experts are split across GPUs (expert parallelism) and every other weight is
sharded evenly. The rack runs ``gpus_per_rack // n`` replicas.

One decode step for a batch of ``B`` sequences costs

    compute  = B x (2 x active params + attention FLOPs at context C)
    memory   = weights read (all non-expert weights + every expert any token hit)
               + B x KV-cache bytes read at context C
    network  = expert-parallel all-to-all: each token's hidden state goes to its
               top-k experts and back, at every MoE layer

    step time = max(compute / FLOPs, memory / HBM bandwidth)
                + network / scale-up bandwidth + per-layer fixed latency

each resource derated by an efficiency factor. These are upper bounds: real
serving stacks land below them, so compare racks and configurations with this,
and calibrate the efficiency factors against measurements when you have them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import Rack
from .model import Model
from .precision import PrecisionPlan


@dataclass(frozen=True)
class Efficiency:
    compute: float = 0.6  # fraction of dense peak FLOPs reached by large GEMMs
    memory: float = 0.8  # fraction of peak HBM bandwidth
    network: float = 0.7  # fraction of scale-up bandwidth reached by all-to-all
    layer_latency_us: float = 8.0  # fixed cost per layer per step (launch, sync, small kernels)
    runtime_reserve_gb: float = 8.0  # per GPU: CUDA/ROCm context, buffers, fragmentation
    max_hbm_fill: float = 0.92
    max_batch_per_gpu: int = 1024  # sequences in flight per GPU; keeps batches near what serving stacks run


@dataclass(frozen=True)
class Workload:
    input_tokens: int = 8192
    output_tokens: int = 1024

    @property
    def mean_context(self) -> float:
        return self.input_tokens + self.output_tokens / 2

    @property
    def max_context(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class DecodePoint:
    gpus: int
    batch: int
    step_s: float
    compute_s: float
    memory_s: float
    network_s: float
    overhead_s: float
    hbm_used_frac: float
    replicas: int

    @property
    def tokens_per_user(self) -> float:
        return 1.0 / self.step_s

    @property
    def tokens_per_replica(self) -> float:
        return self.batch / self.step_s

    @property
    def tokens_per_rack(self) -> float:
        return self.replicas * self.tokens_per_replica

    @property
    def bound(self) -> str:
        parts = {"compute": self.compute_s, "memory": self.memory_s, "network": self.network_s,
                 "latency": self.overhead_s}
        return max(parts, key=parts.get)


class Planner:
    def __init__(self, model: Model, rack: Rack, precision: PrecisionPlan, workload: Workload,
                 eff: Efficiency | None = None, compute_class: str | None = None):
        self.model = model
        self.rack = rack
        self.p = precision
        self.w = workload
        self.eff = eff or Efficiency()
        self.compute_class = compute_class or precision.experts.compute
        self._weights = model.weight_bytes(precision)

    # ------------------------------------------------------------------ memory

    def weight_bytes(self) -> float:
        return self._weights

    def cache_bytes_per_seq(self) -> float:
        return self.model.cache_bytes_per_seq(self.w.max_context, self.p)

    def usable_hbm(self, gpus: int) -> float:
        per_gpu = self.rack.hbm_bytes * self.eff.max_hbm_fill - self.eff.runtime_reserve_gb * 1e9
        return gpus * per_gpu

    def min_gpus(self) -> int | None:
        for n in range(1, self.rack.gpus_per_rack + 1):
            if self.usable_hbm(n) > self._weights + self.cache_bytes_per_seq():
                return n
        return None

    def max_batch(self, gpus: int) -> int:
        free = self.usable_hbm(gpus) - self._weights
        by_memory = max(0, int(free // self.cache_bytes_per_seq()))
        return min(by_memory, gpus * self.eff.max_batch_per_gpu)

    # ------------------------------------------------------------------ decode

    def decode(self, gpus: int, batch: int) -> DecodePoint:
        m, p, r, e = self.model, self.p, self.rack, self.eff
        ctx = self.w.mean_context

        flops = batch * (m.linear_flops_per_token() + m.decode_attention_flops(ctx))
        compute_s = flops / (gpus * r.flops(self.compute_class) * e.compute)

        expert_bytes = 0.0
        for ffn in m.moe_layers():
            expert_bytes += ffn.experts_touched(batch) * ffn.params_per_expert * p.experts.bytes
        always_read = self._weights - m.routed_expert_params * p.experts.bytes - m.embedding_params * p.embeddings.bytes
        always_read -= m.mtp_weight_bytes(p)  # MTP weights are idle without speculative decoding
        cache = batch * m.decode_cache_read_bytes(ctx, p)
        memory_s = (always_read + expert_bytes + cache) / (gpus * r.hbm_bw * e.memory)

        network_s = 0.0
        if gpus > 1:
            moe = m.moe_layers()
            if moe:
                per_layer = 2 * batch * moe[0].top_k * m.hidden_size * p.activations.bytes
                leaving = per_layer * len(moe) * (gpus - 1) / gpus
                network_s = leaving / (gpus * r.scale_up_bw * e.network)

        overhead_s = len(m.layers) * e.layer_latency_us * 1e-6
        step = max(compute_s, memory_s) + network_s + overhead_s
        used = (self._weights + batch * self.cache_bytes_per_seq()) / (gpus * r.hbm_bytes)
        return DecodePoint(gpus, batch, step, compute_s, memory_s, network_s, overhead_s, used,
                           r.gpus_per_rack // gpus)

    def gpu_options(self) -> list[int]:
        lo = self.min_gpus()
        if lo is None:
            return []
        opts = {n for n in (1, 2, 4, 8, 16, 18, 24, 36, 72) if n >= lo}
        opts.add(lo)
        return sorted(n for n in opts if n <= self.rack.gpus_per_rack)

    def best(self, min_tokens_per_user: float, gpus: int | None = None) -> DecodePoint | None:
        """Highest rack throughput whose per-user speed meets the floor."""
        best: DecodePoint | None = None
        for n in [gpus] if gpus else self.gpu_options():
            cap = self.max_batch(n)
            b = 1
            while b <= cap:
                pt = self.decode(n, b)
                if pt.tokens_per_user >= min_tokens_per_user and (
                    best is None or pt.tokens_per_rack > best.tokens_per_rack
                ):
                    best = pt
                b = b * 2 if b < 16 else int(b * 1.25) + 1
            if cap >= 1:
                pt = self.decode(n, cap)
                if pt.tokens_per_user >= min_tokens_per_user and (
                    best is None or pt.tokens_per_rack > best.tokens_per_rack
                ):
                    best = pt
        return best

    # ------------------------------------------------------------------ prefill

    def prefill_seconds(self, gpus: int) -> float:
        """Time to first token for one request on an otherwise idle replica."""
        r, e = self.rack, self.eff
        flops = self.model.prefill_flops(self.w.input_tokens)
        compute_s = flops / (gpus * r.flops(self.compute_class) * e.compute)
        memory_s = self._weights / (gpus * r.hbm_bw * e.memory)
        return max(compute_s, memory_s) + len(self.model.layers) * e.layer_latency_us * 1e-6

    def output_tokens_per_rack_with_prefill(self, pt: DecodePoint) -> float:
        """Output tokens/s for the whole rack when it also does every request's prefill."""
        decode_gpu_s = self.w.output_tokens * pt.gpus / pt.tokens_per_replica
        prefill_gpu_s = self.w.input_tokens / self.prefill_tokens_per_gpu()
        requests_per_s = self.rack.gpus_per_rack / (decode_gpu_s + prefill_gpu_s)
        return requests_per_s * self.w.output_tokens

    def prefill_tokens_per_gpu(self) -> float:
        """Compute-bound prefill throughput per GPU at large batch."""
        flops_per_token = self.model.prefill_flops(self.w.input_tokens) / self.w.input_tokens
        return self.rack.flops(self.compute_class) * self.eff.compute / flops_per_token
