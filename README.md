# rackplan

Speed-of-light inference planning for today's frontier open-weight models on
the two current rack-scale systems:

- **NVIDIA Vera Rubin NVL72** (VR200): 72 Rubin GPUs, 288 GB HBM4 each
- **AMD Helios**: 72 Instinct MI455X GPUs, 432 GB HBM4 each

Given a model, a precision plan and a workload, it answers: how many GPUs does
one replica need, how many replicas fit in a rack, and how many tokens per
second per user and per rack you can expect at best, side by side for both racks.

This is version 2, a rewrite. Version 1 (a generic transformer memory/FLOPs
calculator) is in the git history before this branch.

## Models

| Short name | Repository | Total | Active | Attention |
|---|---|---|---|---|
| `deepseek-v4-pro` | deepseek-ai/DeepSeek-V4-Pro | 1.60T | 49B | Compressed sparse attention: 30 CSA (4:1, top-1024) + 31 HCA (128:1) layers, 128-token window |
| `kimi-k3.1-pro` | moonshotai/Kimi-K3.1-Pro | 2.78T | 104B | 24 MLA layers with DSA sparse attention + 69 Kimi Delta Attention (linear) layers |
| `qwen3.8-2.4t` | Qwen/Qwen3.8-2.4T-A95B | 2.45T | 93B | 23 gated GQA layers + 69 Gated DeltaNet (linear) layers |
| `glm-5.3` | zai-org/GLM-5.3 | 753B | 40B | MLA with DSA sparse attention on all 78 layers |

Each model is built layer by layer from its `config.json` (bundled in
`rackplan/models/`, refreshed from huggingface.co on request). Computed totals
match the parameter counts Hugging Face reports for each checkpoint to within
0.01%, and computed weight sizes match the checkpoint sizes to within 1%; the
tests check both.

## Usage

```bash
pip install -e .            # Python 3.11+, no runtime dependencies

rackplan models                                   # bundled models and racks
rackplan show deepseek-v4-pro                     # params, weight size, KV cache per token
rackplan compare glm-5.3 --input 8k --output 1k   # both racks side by side
rackplan plan kimi-k3.1-pro --rack mi455x_helios --input 128k --min-tps 100 -v
rackplan compare qwen3.8-2.4t --experts nvfp4 --weights fp8   # what-if: requantize
```

Example:

```
$ rackplan compare deepseek-v4-pro --input 128k --output 4k
DeepSeek-V4-Pro  |  experts=mxfp4 weights=fp8 embeddings=bf16 kv=fp8  |  131,072 in / 4,096 out  |  floor 50 tok/s per user
weights 863 GB, cache 0.67 GB per sequence

rack                     GPUs/replica replicas  batch tok/s/user  tok/s/rack   +prefill   HBM    bound  TTFT ms
---------------------------------------------------------------------------------------------------------------
AMD Helios (MI455X)                72        1  40587        119   4,834,691    412,020   90%   memory       10
NVIDIA Vera Rubin NVL72            72        1  26342        150   3,952,964    358,374   89%   memory       11
```

`tok/s/rack` is decode only. `+prefill` is output tokens per second when the
same rack also runs every request's prefill, which is the fairer number for
long inputs.

## How it estimates

Each layer has an attention block and a feed-forward block, and each block type
supplies its own weights, FLOPs (2 per multiply-accumulate) and cache:

| Attention type | Cache per sequence | Work per decoded token |
|---|---|---|
| GQA / sliding window | 2 x KV heads x head dim per token (window: fixed) | all cached tokens (or the window) |
| MLA | (latent rank + RoPE dim) per token | all cached tokens, weight-absorbed |
| MLA + DSA | as MLA, plus indexer keys | indexer scores every token; attention reads only the top-k |
| DeepSeek V4 CSA / HCA | head dim / compression ratio per token, plus a fixed window | window + top-k (CSA) or all compressed entries (HCA) |
| Linear (Gated DeltaNet, KDA) | fixed recurrent state, no per-token growth | read and update the state |

A replica of `n` GPUs splits routed experts across GPUs and shards the rest
evenly. One decode step for a batch of `B` sequences takes

```
max(compute / FLOPs, memory / HBM bandwidth) + all-to-all / scale-up bandwidth + per-layer latency
```

where memory counts every non-expert weight, every expert that at least one
token in the batch was routed to, and the KV cache read at the mean context.
The planner searches GPUs per replica and batch size for the highest rack
throughput that keeps every user above `--min-tps`.

### Assumptions to know

- **These are upper bounds.** Defaults derate peak by 60% (compute), 80% (HBM),
  70% (network) and add 8 µs per layer per step. Independent comparisons of
  roofline estimators put them 40 to 60% above measured latency; calibrate the
  `--*-eff` flags against your own measurements before sizing purchases.
- **Dense FLOPs only.** NVIDIA's 50 PF NVFP4 "inference" figure for Rubin is
  sparse/adaptive; the planner uses the 35 PF dense figure. AMD does not say
  whether MI455X's 40 PF FP4 is dense; it is treated as dense and flagged.
- **FP4 experts run at the FP4 rate**, which assumes 4-bit activations too. For
  weight-only FP4 with FP8 activations, pass `--compute fp8`.
- Batches are capped at `--max-batch-per-gpu` (1,024) sequences per GPU.
- Not modelled yet: speculative decoding (MTP weights are stored but idle),
  prefill/decode disaggregation across racks, expert load imbalance, and
  multi-rack scale-out.

## Hardware profiles

`rackplan/hardware/*.toml` holds one file per rack with a source URL for every
number and a `[confirmed]` table. Unconfirmed figures as of 2026-12-20:

- VR200 HBM4 bandwidth: 19.2 TB/s on NVIDIA's product page, 22 TB/s in its developer blog
- VR200 NVLink 6 and Helios UALink per-GPU bandwidth: direction not stated consistently
- MI455X FP4 (dense or sparse) and BF16 (from a chart only)

Edit the TOML files as vendors publish final numbers.

## Tests

```bash
pip install -e .[test]
pytest
```
