"""Check each model builder against numbers published with the checkpoint.

Reference totals are the parameter counts and checkpoint sizes Hugging Face
reports for each repository (``/api/models/<repo>?expand[]=safetensors``),
read on 2026-12-20.
"""

import pytest

from rackplan import hf, precision

REFERENCE = {
    # repo: (total params, checkpoint bytes, stated active params)
    "deepseek-ai/DeepSeek-V4-Pro": (1_598_839_674_782, 864_732_335_428, 49e9),
    "moonshotai/Kimi-K3.1-Pro": (2_780_110_363_392, 1_561_352_937_446, 104e9),
    "Qwen/Qwen3.8-2.4T-A95B": (2_446_182_725_504, 4_892_365_787_113, 95e9),
    "zai-org/GLM-5.3": (753_329_940_480, 755_643_409_571, 40e9),
}


def native(repo):
    n = hf.native_precision(repo)
    return precision.PrecisionPlan(
        experts=precision.get(n["experts"]),
        weights=precision.get(n["weights"]),
        embeddings=precision.get(n["embeddings"]),
        kv_cache=precision.get(n["kv_cache"]),
    )


@pytest.mark.parametrize("repo", REFERENCE)
def test_total_params_match_checkpoint(repo):
    total, _, _ = REFERENCE[repo]
    model = hf.load_model(repo)
    assert model.total_params == pytest.approx(total, rel=0.005)


@pytest.mark.parametrize("repo", REFERENCE)
def test_weight_bytes_match_checkpoint_size(repo):
    _, size, _ = REFERENCE[repo]
    model = hf.load_model(repo)
    assert model.weight_bytes(native(repo)) == pytest.approx(size, rel=0.02)


@pytest.mark.parametrize("repo", REFERENCE)
def test_active_params_near_stated(repo):
    _, _, active = REFERENCE[repo]
    model = hf.load_model(repo)
    # vendors differ on whether the embedding table counts as "active"
    with_embed = model.active_params + model.embedding_params
    assert min(abs(model.active_params / active - 1), abs(with_embed / active - 1)) < 0.03


def test_deepseek_v4_kv_cache_per_token():
    # 30 CSA layers x (512 + 128)/4 + 31 HCA layers x 512/128 values, 2 bytes each = 9,848 B (9.617 KiB)
    model = hf.load_model("deepseek-v4-pro")
    bf16 = precision.get("bf16")
    plan = precision.PrecisionPlan(bf16, bf16, bf16, bf16)
    assert model.kv_bytes_per_token(plan) == 9848


def test_glm_kv_cache_per_token():
    # 78 MLA layers x (512 + 64) latent + 21 indexer layers x 128 keys
    model = hf.load_model("glm-5.3")
    fp8 = precision.get("fp8")
    plan = precision.PrecisionPlan(fp8, fp8, fp8, fp8)
    assert model.kv_bytes_per_token(plan) == 78 * 576 + 21 * 128


def test_linear_attention_layers_have_no_growing_cache():
    model = hf.load_model("qwen3.8-2.4t")
    linear = [l for l in model.layers if l.attention.kind == "gated-deltanet"]
    assert len(linear) == 69
    assert all(l.attention.cache_elems_per_token() == 0 for l in linear)


def test_every_target_model_has_sparse_or_linear_attention_mix():
    mixes = {repo: hf.load_model(repo).attention_mix() for repo in REFERENCE}
    assert mixes["deepseek-ai/DeepSeek-V4-Pro"] == {"hca": 31, "csa": 30}
    assert mixes["moonshotai/Kimi-K3.1-Pro"] == {"kda": 69, "mla+dsa": 24}
    assert mixes["zai-org/GLM-5.3"] == {"mla+dsa": 78}
