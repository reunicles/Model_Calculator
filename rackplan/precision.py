"""Number formats and their storage cost.

Block-scaled formats carry a shared scale per block of values, so their
effective size is slightly above the element width:

* NVFP4: 4-bit E2M1 values, one FP8 (E4M3) scale per 16 values, plus a
  per-tensor FP32 scale (negligible) -> 4 + 8/16 = 4.5 bits.
* MXFP4 (OCP): 4-bit E2M1 values, one E8M0 scale per 32 values
  -> 4 + 8/32 = 4.25 bits.
* FP8 with 128x128 block scales (DeepSeek/GLM checkpoints): the FP32 scale
  per 16,384 values is negligible, so we treat it as 8 bits.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Precision:
    name: str
    bits: float  # effective bits per value, including block-scale overhead
    compute: str  # which tensor-core rate a matmul in this format uses

    @property
    def bytes(self) -> float:
        return self.bits / 8.0


PRECISIONS: dict[str, Precision] = {
    p.name: p
    for p in (
        Precision("fp32", 32, "fp32"),
        Precision("bf16", 16, "bf16"),
        Precision("fp16", 16, "bf16"),
        Precision("fp8", 8, "fp8"),
        Precision("mxfp8", 8.25, "fp8"),
        Precision("nvfp4", 4.5, "fp4"),
        Precision("mxfp4", 4.25, "fp4"),
    )
}

ALIASES = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "e4m3": "fp8",
    "fp4": "mxfp4",
}


def get(name: str) -> Precision:
    key = name.lower().strip()
    key = ALIASES.get(key, key)
    if key not in PRECISIONS:
        raise ValueError(f"unknown precision {name!r}; choose from {', '.join(PRECISIONS)}")
    return PRECISIONS[key]


@dataclass(frozen=True)
class PrecisionPlan:
    """Storage format for each part of the model at serving time."""

    experts: Precision  # routed-expert weights (the bulk of an MoE)
    weights: Precision  # every other linear layer (attention, shared experts, dense MLP)
    embeddings: Precision  # token embedding and LM head
    kv_cache: Precision  # attention KV cache / compressed latents
    state: Precision = PRECISIONS["fp32"]  # recurrent state of linear-attention layers
    activations: Precision = PRECISIONS["fp8"]  # tensors sent between GPUs

    def describe(self) -> str:
        return (
            f"experts={self.experts.name} weights={self.weights.name} "
            f"embeddings={self.embeddings.name} kv={self.kv_cache.name}"
        )
