"""Build a ``Model`` from a Hugging Face ``config.json``.

Configs for the supported models ship in ``rackplan/models/`` so the tool works
offline; ``fetch_config`` refreshes them from huggingface.co.

Each builder spells out the weight shapes for one architecture family. Where a
config leaves a shape implicit, the comment says what was assumed; the tests
check every builder's total against the parameter count Hugging Face reports
for the published checkpoint.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Callable

from .model import (
    CompressedAttention,
    DenseFFN,
    FullAttention,
    Indexer,
    Layer,
    LatentAttention,
    LinearAttention,
    MoEFFN,
    Model,
)

MODELS_DIR = Path(__file__).parent / "models"

# Short names for the bundled models.
CATALOG = {
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
    "kimi-k3.1-pro": "moonshotai/Kimi-K3.1-Pro",
    "qwen3.8-2.4t": "Qwen/Qwen3.8-2.4T-A95B",
    "glm-5.3": "zai-org/GLM-5.3",
}


def _cache_path(repo: str) -> Path:
    return MODELS_DIR / (repo.replace("/", "__") + ".json")


def fetch_config(repo: str, refresh: bool = False) -> dict:
    path = _cache_path(repo)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 (fixed https host)
        data = json.load(resp)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return data


def resolve(name: str) -> str:
    return CATALOG.get(name.lower(), name)


def load_model(name: str, refresh: bool = False) -> Model:
    repo = resolve(name)
    config = fetch_config(repo, refresh=refresh)
    model_type = config.get("model_type")
    if model_type not in BUILDERS:
        raise ValueError(
            f"{repo}: architecture {model_type!r} is not supported yet "
            f"(supported: {', '.join(sorted(BUILDERS))})"
        )
    return BUILDERS[model_type](config, repo)


# --------------------------------------------------------------------------- helpers


def gated_mlp(hidden: int, inner: int) -> int:
    """SwiGLU-style MLP: gate, up and down projections."""
    return 3 * hidden * inner


def mla_params(h: int, heads: int, q_lora: int, kv_lora: int, nope: int, rope: int, v: int) -> int:
    q = h * q_lora + q_lora + q_lora * heads * (nope + rope)
    kv = h * (kv_lora + rope) + kv_lora + kv_lora * heads * (nope + v)
    o = heads * v * h
    return q + kv + o


def dsa_indexer_params(h: int, q_lora: int, heads: int, dim: int) -> int:
    # wq_b (from the shared q latent), wk, k layernorm (weight + bias), per-head weights
    return q_lora * heads * dim + h * dim + 2 * dim + h * heads


def _name(repo: str) -> str:
    return repo.split("/")[-1]


# --------------------------------------------------------------------------- GLM-5.3


def build_glm_moe_dsa(c: dict, repo: str) -> Model:
    h, heads = c["hidden_size"], c["num_attention_heads"]
    q_lora, kv_lora = c["q_lora_rank"], c["kv_lora_rank"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    ih, idim, topk = c["index_n_heads"], c["index_head_dim"], c["index_topk"]
    n_layers = c["num_hidden_layers"]
    indexer_types = c.get("indexer_types") or ["full"] * n_layers
    mlp_types = c.get("mlp_layer_types") or (
        ["dense"] * c["first_k_dense_replace"] + ["sparse"] * (n_layers - c["first_k_dense_replace"])
    )

    attn_base = mla_params(h, heads, q_lora, kv_lora, nope, rope, v)
    idx_params = dsa_indexer_params(h, q_lora, ih, idim)
    moe = MoEFFN(
        n_experts=c["n_routed_experts"],
        top_k=c["num_experts_per_tok"],
        params_per_expert=gated_mlp(h, c["moe_intermediate_size"]),
        shared_params=c["n_shared_experts"] * gated_mlp(h, c["moe_intermediate_size"])
        + h * c["n_routed_experts"]
        + c["n_routed_experts"],
    )

    def layer(i: int) -> Layer:
        own = indexer_types[i] == "full"
        attn = LatentAttention(
            params=attn_base + (idx_params if own else 0),
            heads=heads,
            kv_lora_rank=kv_lora,
            rope_dim=rope,
            qk_nope_dim=nope,
            v_dim=v,
            indexer=Indexer(ih, idim, topk, idx_params if own else 0, caches_keys=own),
            kind="mla+dsa",
        )
        ffn = DenseFFN(gated_mlp(h, c["intermediate_size"])) if mlp_types[i] == "dense" else moe
        return Layer(attn, ffn, norm_params=2 * h)

    layers = [layer(i) for i in range(n_layers)]
    vocab = c["vocab_size"]
    mtp_layer = attn_base + idx_params + moe.params + 2 * h
    mtp = c.get("num_nextn_predict_layers", 0) * (mtp_layer + 2 * h * h + 3 * h)
    return Model(
        name=_name(repo),
        repo=repo,
        hidden_size=h,
        layers=layers,
        embedding_params=vocab * h,
        head_params=vocab * h,
        mtp_params=mtp,
        other_params=h,
        notes=[
            f"MLA with DSA sparse attention on all {n_layers} layers (top-{topk}); "
            f"{indexer_types.count('full')} layers run their own indexer, the rest reuse its picks"
        ],
    )


# --------------------------------------------------------------------------- DeepSeek V4


def build_deepseek_v4(c: dict, repo: str) -> Model:
    h, heads, hd = c["hidden_size"], c["num_attention_heads"], c["head_dim"]
    q_lora, o_lora, o_groups = c["q_lora_rank"], c["o_lora_rank"], c["o_groups"]
    window = c["sliding_window"]
    ih, idim, topk = c["index_n_heads"], c["index_head_dim"], c["index_topk"]
    hc = c.get("hc_mult", 1)
    n_layers = c["num_hidden_layers"]
    ratios = c["compress_ratios"]

    # Query low-rank path, a single shared KV head (MQA), grouped low-rank output.
    attn_base = (
        h * q_lora + q_lora
        + q_lora * heads * hd
        + h * hd + hd
        + heads * hd * o_lora  # wo_a: o_groups blocks of (heads*hd/o_groups) x o_lora
        + o_groups * o_lora * h  # wo_b
        + heads  # attention sinks
    )

    def compressor(dim: int, ratio: int) -> int:
        overlap = 2 if ratio == 4 else 1  # CSA compresses overlapping windows
        return 2 * h * dim * overlap + ratio * dim * overlap + dim  # kv + gate, position bias, norm

    idx_params = q_lora * ih * idim + h * ih + compressor(idim, 4)
    # Hyper-connections: hc_mult parallel residual streams mixed before attention and FFN.
    hc_params = 2 * (hc * h * (2 * hc + hc * hc) + (2 * hc + hc * hc) + 3)

    moe = MoEFFN(
        n_experts=c["n_routed_experts"],
        top_k=c["num_experts_per_tok"],
        params_per_expert=gated_mlp(h, c["moe_intermediate_size"]),
        shared_params=c["n_shared_experts"] * gated_mlp(h, c["moe_intermediate_size"])
        + h * c["n_routed_experts"]
        + c["n_routed_experts"],
    )

    def attention(ratio: int) -> CompressedAttention:
        has_idx = ratio == 4
        params = attn_base + (compressor(hd, ratio) if ratio else 0) + (idx_params if has_idx else 0)
        return CompressedAttention(
            params=params,
            heads=heads,
            head_dim=hd,
            ratio=ratio,
            window=window,
            indexer=Indexer(ih, idim, topk, idx_params) if has_idx else None,
            kind="csa" if has_idx else ("hca" if ratio else "swa"),
        )

    layers = [Layer(attention(ratios[i]), moe, norm_params=2 * h + hc_params) for i in range(n_layers)]
    vocab = c["vocab_size"]
    n_mtp = c.get("num_nextn_predict_layers", 0)
    mtp_ratio = ratios[n_layers] if len(ratios) > n_layers else 0
    mtp = n_mtp * (attention(mtp_ratio).params + moe.params + 2 * h + hc_params + 2 * h * h + 3 * h)
    return Model(
        name=_name(repo),
        repo=repo,
        hidden_size=h,
        layers=layers,
        embedding_params=vocab * h,
        head_params=vocab * h,
        mtp_params=mtp,
        other_params=h + hc * h * hc + hc,
        notes=[
            f"Compressed attention with a {window}-token sliding window: "
            f"{ratios[:n_layers].count(4)} CSA layers (4:1 compression, top-{topk} sparse), "
            f"{ratios[:n_layers].count(128)} HCA layers (128:1 compression, dense)",
            "Some weight shapes (compressor, hyper-connections) are inferred from the paper; "
            "they are under 1% of parameters",
        ],
    )


# --------------------------------------------------------------------------- Kimi (Kimi Linear)


def build_kimi_linear(c: dict, repo: str) -> Model:
    full = c
    if "text_config" in c:
        c = c["text_config"]
    h, n_layers = c["hidden_size"], c["num_hidden_layers"]
    lin = c["linear_attn_config"]
    full_layers = set(lin["full_attn_layers"])  # 1-based layer numbers
    dsa = c.get("dsa_config") or {}
    dsa_layers = set(dsa.get("dsa_layers", []))

    heads, q_lora, kv_lora = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    mla = mla_params(h, heads, q_lora, kv_lora, nope, rope, v)
    if c.get("mla_use_output_gate"):
        mla += h * heads * v
    idx_params = dsa_indexer_params(h, q_lora, dsa["index_num_heads"], dsa["index_head_dim"]) if dsa else 0

    kh, kd = lin["num_heads"], lin["head_dim"]
    inner = kh * kd
    # Kimi Delta Attention: q, k, v, full-rank forget and output gates, beta, output projection,
    # short convolutions on q/k/v, per-channel decay.
    kda = 6 * h * inner + h * kh + 3 * inner * lin["short_conv_kernel_size"] + inner + kh + kd

    latent = c.get("routed_expert_hidden_size") or h
    moe = MoEFFN(
        n_experts=c["num_experts"],
        top_k=c["num_experts_per_token"],
        params_per_expert=gated_mlp(latent, c["moe_intermediate_size"]),
        # shared experts also run at the latent width
        shared_params=c["num_shared_experts"] * gated_mlp(latent, c["moe_intermediate_size"])
        + h * c["num_experts"]
        + c["num_experts"]
        + (2 * h * latent + latent if latent != h else 0),  # latent down/up projections + norm
    )
    dense = DenseFFN(gated_mlp(h, c["intermediate_size"]))
    k_dense = c.get("first_k_dense_replace", 0)

    def layer(n: int) -> Layer:  # n is 1-based
        if n in full_layers:
            attn = LatentAttention(
                params=mla + (idx_params if n in dsa_layers else 0),
                heads=heads,
                kv_lora_rank=kv_lora,
                rope_dim=rope,
                qk_nope_dim=nope,
                v_dim=v,
                indexer=Indexer(dsa["index_num_heads"], dsa["index_head_dim"], dsa["index_topk"], idx_params)
                if n in dsa_layers
                else None,
                kind="mla+dsa" if n in dsa_layers else "mla",
            )
        else:
            attn = LinearAttention(params=kda, heads=kh, key_dim=kd, value_dim=kd, conv_channels=3 * inner,
                                   conv_kernel=lin["short_conv_kernel_size"], kind="kda")
        return Layer(attn, dense if n <= k_dense else moe, norm_params=2 * h)

    layers = [layer(n) for n in range(1, n_layers + 1)]
    vocab = c["vocab_size"]

    vision = 0
    vc = full.get("vision_config")
    if vc:
        vh, vi, qkv = vc["vt_hidden_size"], vc["vt_intermediate_size"], vc["qkv_hidden_size"]
        per_layer = 3 * vh * qkv + qkv * vh + 2 * vh * vi + 4 * vh
        merged = vh * vc["merge_kernel_size"][0] * vc["merge_kernel_size"][1]
        projector = merged * h + h * h
        vision = vc["vt_num_hidden_layers"] * per_layer + projector + 3 * 14 * 14 * vh

    return Model(
        name=_name(repo),
        repo=repo,
        hidden_size=h,
        layers=layers,
        embedding_params=vocab * h,
        head_params=vocab * h,
        other_params=h + vision,
        notes=[
            f"Hybrid: {len(full_layers)} MLA layers with DSA sparse attention (top-{dsa.get('index_topk')}), "
            f"{n_layers - len(full_layers)} Kimi Delta Attention (linear) layers",
            f"Latent MoE: routed experts run at width {latent} instead of {h}",
            "Includes the vision encoder in the parameter count",
        ],
    )


# --------------------------------------------------------------------------- Qwen3.5/3.8 MoE


def build_qwen3_5_moe(c: dict, repo: str) -> Model:
    if "text_config" in c:
        c = c["text_config"]
    h, n_layers = c["hidden_size"], c["num_hidden_layers"]
    heads, kvh, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    gate = 2 if c.get("attn_output_gate") else 1
    full_attn = h * heads * hd * gate + 2 * h * kvh * hd + heads * hd * h + 2 * hd

    lkh, lkd = c["linear_num_key_heads"], c["linear_key_head_dim"]
    lvh, lvd = c["linear_num_value_heads"], c["linear_value_head_dim"]
    conv_ch = 2 * lkh * lkd + lvh * lvd
    k = c["linear_conv_kernel_dim"]
    gdn = (
        h * conv_ch  # in_proj_qkv
        + h * lvh * lvd  # in_proj_z (output gate)
        + 2 * h * lvh  # in_proj_a, in_proj_b
        + conv_ch * k
        + 2 * lvh
        + lvd
        + lvh * lvd * h  # out_proj
    )

    moe = MoEFFN(
        n_experts=c["num_experts"],
        top_k=c["num_experts_per_tok"],
        params_per_expert=gated_mlp(h, c["moe_intermediate_size"]),
        shared_params=gated_mlp(h, c["shared_expert_intermediate_size"]) + h + h * c["num_experts"],
    )
    types = c.get("layer_types") or [
        "full_attention" if (i + 1) % c["full_attention_interval"] == 0 else "linear_attention"
        for i in range(n_layers)
    ]

    def layer(t: str) -> Layer:
        if t == "full_attention":
            attn = FullAttention(params=full_attn, heads=heads, kv_heads=kvh, head_dim=hd)
        else:
            attn = LinearAttention(params=gdn, heads=lvh, key_dim=lkd, value_dim=lvd,
                                   conv_channels=conv_ch, conv_kernel=k, kind="gated-deltanet")
        return Layer(attn, moe, norm_params=2 * h)

    layers = [layer(t) for t in types]
    vocab = c["vocab_size"]
    mtp = c.get("mtp_num_hidden_layers", 0) * (full_attn + moe.params + 2 * h + 2 * h * h + 3 * h)
    return Model(
        name=_name(repo),
        repo=repo,
        hidden_size=h,
        layers=layers,
        embedding_params=vocab * h,
        head_params=0 if c.get("tie_word_embeddings") else vocab * h,
        mtp_params=mtp,
        other_params=h,
        notes=[
            f"Hybrid: {types.count('full_attention')} gated GQA layers, "
            f"{types.count('linear_attention')} Gated DeltaNet (linear) layers; no sparse attention",
        ],
    )


BUILDERS: dict[str, Callable[[dict, str], Model]] = {
    "glm_moe_dsa": build_glm_moe_dsa,
    "deepseek_v4": build_deepseek_v4,
    "kimi_linear": build_kimi_linear,
    "kimi_k3": build_kimi_linear,
    "kimi_k31": build_kimi_linear,
    "qwen3_5_moe_text": build_qwen3_5_moe,
    "qwen3_5_moe": build_qwen3_5_moe,
}


# --------------------------------------------------------------------------- precision


def native_precision(name: str) -> dict[str, str]:
    """Formats the published checkpoint uses, read from its config."""
    c = fetch_config(resolve(name))
    text = c.get("text_config", c)
    q = c.get("quantization_config") or text.get("quantization_config") or {}
    base = "bf16"
    experts = "bf16"
    if q.get("quant_method") == "fp8":
        base = experts = "fp8"
    fmt = str(q.get("format", ""))
    if "mxfp4" in fmt:
        experts = "mxfp4"  # Kimi: routed experts in MXFP4, the rest left in BF16
    if c.get("expert_dtype") == "fp4":
        experts = "mxfp4"  # DeepSeek V4: FP4 experts with E8M0 (MX-style) scales
    return {"experts": experts, "weights": base, "embeddings": "bf16", "kv_cache": "fp8"}
